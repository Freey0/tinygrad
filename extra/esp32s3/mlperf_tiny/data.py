"""The test sets of MLPerf Tiny as the official runner reads them, and the calibration sets. What cannot be downloaded in this form is made from the
same public data, as the official scripts do it. If you have the official files of a test set, put them in its folder in OUT/datasets, with
y_labels.csv"""
from __future__ import annotations
import concurrent.futures, io, json, pathlib, time, urllib.error, urllib.request, wave, zipfile
from collections.abc import Iterable
import numpy as np
from tinygrad import Context
from tinygrad.helpers import fetch, unwrap
from tinygrad.nn.datasets import cifar

COMMIT = "4addd0fa08d216e20637637874e084895f289da4"  # of mlcommons/tiny, the first after the results of v1.4
OUT = pathlib.Path(__file__).resolve().parent / "build" / COMMIT[:7]  # so files of two commits are never mixed
ENERGYRUNNER = "https://github.com/eembc/energyrunner/archive/cf7c2f2634608a7c0ea7458ab7cb3379f2863424.tar.gz"  # has the files of kws01
COCO = "http://images.cocodataset.org"
TOYADMOS = "https://zenodo.org/records/3678171/files/dev_data_ToyCar.zip?download=1"

def official(path:str) -> pathlib.Path:
  """A file of the official repo. They keep their places, the runner and the firmware use them as they are"""
  return fetch(f"https://raw.githubusercontent.com/mlcommons/tiny/{COMMIT}/benchmark/{path}", name=OUT / "tiny" / path)

def labels(name:str) -> list[list[str]]:  # file, number of classes, class, and for ad01 the bytes of a window and from one window to the next
  lines = official(f"evaluation/datasets/{name}/y_labels.csv").read_text().splitlines()
  return [[x.strip() for x in line.split(",")] for line in lines if line.strip()]

# *** images ***

def _cifar(indices:str) -> np.ndarray:
  with Context(DEV="CPU"): images = cifar()[2].numpy()
  return images[np.load(official(f"training/image_classification/{indices}.npy")).astype(int).flatten()].transpose(0, 2, 3, 1)

def _photo(path:str) -> np.ndarray:  # of COCO, 96x96
  import cv2
  with urllib.request.urlopen(f"{COCO}/{path}", timeout=60) as r: raw = np.frombuffer(r.read(), np.uint8)
  img = unwrap(cv2.imdecode(raw, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION))
  # resize(anti_aliasing=True) of skimage: a blur, then bilinear. And it was stored as a JPEG once more
  sy, sx = [max(0, (n/96 - 1)/2) for n in img.shape[:2]]
  img = cv2.GaussianBlur(np.divide(img, 255), [2*int(4*s + 0.5) + 1 for s in (sx, sy)], sx, sigmaY=sy, borderType=cv2.BORDER_REFLECT_101)
  img = (255*cv2.resize(img, (96, 96), interpolation=cv2.INTER_LINEAR)).astype(np.uint8)
  jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
  return cv2.cvtColor(unwrap(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)), cv2.COLOR_BGR2RGB)

def _photos(paths:Iterable[str]) -> np.ndarray:
  with concurrent.futures.ThreadPoolExecutor(16) as pool: return np.stack(list(pool.map(_photo, paths)))

# *** sounds ***

class _Remote(io.RawIOBase):
  """A file on a server, only what is read is loaded: 250 files out of a zip of 1.8 GB"""
  def __init__(self, url:str):
    self.url, self.at = url, 0
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r: self.size = int(r.headers["content-length"])
  def seekable(self) -> bool: return True
  def readable(self) -> bool: return True
  def tell(self) -> int: return self.at
  def seek(self, offset:int, whence:int=0) -> int:
    self.at = offset + (0, self.at, self.size)[whence]
    return self.at
  def readinto(self, buf) -> int:
    if not (n:=min(len(buf), self.size - self.at)): return 0
    part = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{self.at+n-1}"})
    for wait in (5, 15, 30, 60, None):
      try:
        with urllib.request.urlopen(part, timeout=60) as r: got = r.read()
        break
      except (urllib.error.URLError, TimeoutError):  # it wants fewer requests in a minute
        if wait is None: raise
        time.sleep(wait)
    buf[:len(got)], self.at = got, self.at + len(got)
    return len(got)

def _triangles(corners:np.ndarray, bins:np.ndarray) -> np.ndarray:
  """The filters of a mel spectrogram, each goes from one corner to the second next: how much of each bin of the FFT they let through"""
  up = (bins - corners[:-1, None]) / np.diff(corners)[:, None]
  return np.maximum(0, np.minimum(up[:-1], 1 - up[1:]))

def _spectrogram(wav:bytes) -> np.ndarray:
  """200 frames of 128 values in dB: librosa.feature.melspectrogram(n_fft=1024, hop_length=512, n_mels=128), its frames 50 to 250"""
  with wave.open(io.BytesIO(wav)) as f: x = np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32768
  frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 512, mode="reflect"), 1024)[50*512:250*512:512] * np.hanning(1025)[:1024]
  # the triangles have their corners at equal steps of mel: linear up to 1000 Hz, then logarithmic
  mel = np.linspace(0, 15 + np.log(8)*27/np.log(6.4), 130)
  hz = np.where(mel < 15, mel*200/3, 1000*np.exp((mel - 15)*np.log(6.4)/27))
  triangles = _triangles(hz, np.linspace(0, 8000, 513)) * (2 / (hz[2:] - hz[:-2]))[:, None]
  return (10*np.log10(np.abs(np.fft.rfft(frames))**2 @ triangles.T + np.finfo(float).eps)).astype(np.float32)

def _sounds(names:Iterable[str]) -> list[np.ndarray]:
  def some(names:list[str]) -> list[np.ndarray]:
    with zipfile.ZipFile(io.BufferedReader(_Remote(TOYADMOS), 1 << 18)) as z: return [_spectrogram(z.read(f"ToyCar/{n}")) for n in names]
  names, jobs = list(names), 4
  with concurrent.futures.ThreadPoolExecutor(jobs) as pool: parts = list(pool.map(some, [names[i::jobs] for i in range(jobs)]))
  return [parts[i % jobs][i // jobs] for i in range(len(names))]

# *** the sets ***

def test_set(name:str) -> pathlib.Path:
  """The folder of kws01, vww01, ic01 or ad01"""
  if (done:=(dst:=OUT / "datasets" / name) / "y_labels.csv").exists(): return dst
  dst.mkdir(parents=True, exist_ok=True)
  files = [row[0] for row in labels(name)]
  if name == "kws01": data:Iterable = [(d / f).read_bytes() for d in fetch(ENERGYRUNNER, extract=True).glob("*/datasets/kws01") for f in files]
  elif name == "ic01": data = _cifar("perf_samples_idxs")
  elif name == "vww01": data = _photos("val2017/" + f.replace(".bin", ".jpg") for f in files)
  else: data = _sounds("test/" + f.replace("_hist_librosa.bin", ".wav") for f in files)
  for f, x in zip(files, data, strict=True): (dst / f).write_bytes(x if isinstance(x, bytes) else x.tobytes())
  done.write_bytes(official(f"evaluation/datasets/{name}/y_labels.csv").read_bytes())  # the last one: now the folder is complete
  return dst

def windows(sound:np.ndarray, size:int=5*128, step:int=128) -> np.ndarray:  # for ad01: 5 frames each
  return np.lib.stride_tricks.sliding_window_view(sound.reshape(-1), size)[::step]

def recording() -> tuple[np.ndarray, list[list[float]]]:
  """The 20 minutes of sww01: what the model reads every 32 ms, the last 30 frames, and from when to when the wakeword is said, in seconds"""
  words = json.loads(official("runner/sww_data_dir/sww_long_test.json").read_text())[0]["detection_windows"]
  # the one that the test plays. There is another long_wav.wav in sww_data_dir, with the words at other times
  with wave.open(str(official("runner/sd_card/long_wav.wav"))) as f: x = np.frombuffer(f.readframes(f.getnframes()), np.int16)[::2] / 32768  # stereo
  # get_lfbe_func in training/streaming_wakeword/get_dataset.py: 40 values from 0 to 1 for every 512 samples
  x[1:] -= 0.96875 * x[:-1]
  power = np.abs(np.fft.rfft(windows(x, 1024, 512) * np.hamming(1024)))**2 / 1024
  mel = 1127*np.log(1 + np.linspace(0, 8000, 513)/700)
  frames = np.clip((10*np.log10(np.maximum(power @ _triangles(np.linspace(0, mel[-1], 42), mel).T, 1e-30)) + 52) / 64, 0, 1)
  return windows(frames.astype(np.float32), 30*40, 40), words

def detections(p:np.ndarray, words:list[list[float]]) -> tuple[int, int]:
  """How many words were missed, and the false alarms, counted as the runner does it. p: of the wakeword, for each window of the recording"""
  heard, missed, false = (np.nonzero(p > 0.95)[0] + 30) * 32 / 1000, 0, 0  # when: the first window needs 30 frames
  for start, stop in words:
    this = (heard >= start) & (heard <= stop + 2)
    missed, heard = missed + (not this.any()), heard[~this]
  while len(heard): heard, false = heard[heard > heard[0] + 1], false + 1  # those of one second are one
  return missed, false

def calibration_set(name:str) -> np.ndarray|None:
  """Some of the official calibration samples, with the values of the test files. None for kws01: that would be 2 GB of speech"""
  if name == "kws01": return None
  if name == "sww01": return np.load(official("training/streaming_wakeword/calibration_samples.npz"))["specs"]
  if (f:=OUT / f"calibration/{name}.npy").exists(): return np.load(f)
  if name == "ic01": x = _cifar("calibration_samples_idxs")[:100]
  elif name == "vww01":
    photos = [line.strip() for line in official("training/visual_wake_words/calibration_data.txt").read_text().splitlines() if ".jpg" in line]
    x = _photos(f"{p.split('_')[1]}/{p}" for p in photos)
  else:  # the cars 1 to 4, the others are in another archive
    sounds = [s.split("/")[-1] for s in official("training/anomaly_detection/calibration.txt").read_text().split()]
    x = np.concatenate([windows(s)[::7] for s in _sounds("train/" + s for s in [s for s in sounds if s.split("_")[2] <= "04"][::40])])
  f.parent.mkdir(parents=True, exist_ok=True)
  np.save(f, x)
  return x
