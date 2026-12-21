# Foundation encoders

Pretrained EEG foundation models, registered as `zoo/fm/<name>` and installed with
`pip install 'physioex-zoo[foundation]'`. They are frozen encoders without a
sleep-staging head: they map multichannel EEG epochs to embeddings.

The zoo does **not** re-host their weights. Each encoder downloads them from its authors'
own source at a pinned revision, and prints and logs the licence of origin when loaded.
That licence, not the zoo's MIT licence, governs the weights.

```python
from physioex.models import load_from_pretrained

enc = load_from_pretrained("zoo/fm/cbramod")  # prints the original licence
```

Input: cache v2 profile `eeg_multi`, EEG sites F3, F4, C3, C4, O1, O2, resampled to each
model's native rate (`physioex_zoo.foundation.eeg_multi_windows`).

## Licence of origin

| model | reference | native rate | licence of origin | pinned source | card |
|---|---|---|---|---|---|
| `zoo/fm/cbramod` | Wang et al., CBraMod, ICLR 2025 | 200 Hz | BSD-3-Clause | hf `braindecode/cbramod-pretrained` @ `f97752d786` | [card](https://huggingface.co/braindecode/cbramod-pretrained) |
| `zoo/fm/bendr` | Kostas et al., BENDR, Front. Hum. Neurosci. 2021 | 256 Hz | BSD-3-Clause | hf `braindecode/braindecode-bendr` @ `c8065b74b3` | [card](https://huggingface.co/braindecode/braindecode-bendr) |
| `zoo/fm/labram` | Jiang et al., LaBraM, ICLR 2024 | 200 Hz | MIT | [url](https://raw.githubusercontent.com/935963004/LaBraM/c431221e6cfd23dbfa9950e0180682fb322b0548/checkpoints/labram-base.pth) | [card](https://github.com/935963004/LaBraM) |
| `zoo/fm/biot` | Yang et al., BIOT, NeurIPS 2023 | 200 Hz | MIT | github `ycq091044/BIOT` @ `d138e32634` | [card](https://github.com/ycq091044/BIOT) |
| `zoo/fm/sleepfm` | Thapa et al., SleepFM-Clinical | 128 Hz | NOASSERTION (see repository LICENSE) | github `zou-group/sleepfm-clinical` @ `2bcbae04c3` | [card](https://github.com/zou-group/sleepfm-clinical) |
| `zoo/fm/tfc` | Zhang et al., TF-C, NeurIPS 2022 | 100 Hz | MIT | github `mims-harvard/TFC-pretraining` @ `96675826e9` | [card](https://github.com/mims-harvard/TFC-pretraining) |
| `zoo/fm/reve` | El Ouahidi et al., REVE | 200 Hz | reve-responsible-use-license-v1.0 (positions bank: unspecified) | hf `brain-bzh/reve-base` @ `33841986f6` | [card](https://huggingface.co/brain-bzh/reve-base) |
| `zoo/fm/sjepa` | Guetschel et al., S-JEPA | 128 Hz | MIT | hf `braindecode/SignalJEPA-pretrained` @ `3241dff68c` | [card](https://huggingface.co/braindecode/SignalJEPA-pretrained) |
| `zoo/fm/neurolm` | Jiang et al., NeuroLM, ICLR 2025 | 200 Hz | CC-BY-4.0 | hf `Weibang/NeuroLM` @ `eddfff5c64` | [card](https://huggingface.co/Weibang/NeuroLM) |

Licences were read from each source at the pinned revision; `NOASSERTION` / `unspecified` means the source declares none. Check the original terms before any use beyond research.
