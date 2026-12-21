# The grid

Each member pairs an epoch encoder (rows: one 30-s epoch to a feature vector) with a sequence encoder (columns: context over the sequence of epochs). Cells give the test κ of the published `S3_F` model on held-out subjects of its training set and link to the model card; `–` means not published.

## MASS SS01-SS05 (`zoo/mass/...`)

| epoch \ sequence | `gru` | `mamba` | `mlstm` | `s4d` | `slstm` | `tcn` | `tf` |
|---|---|---|---|---|---|---|---|
| `lstm` | [0.820](cards/mass-lstm-gru-s42.md) | [0.821](cards/mass-lstm-mamba-s42.md) | [0.813](cards/mass-lstm-mlstm-s42.md) | [0.820](cards/mass-lstm-s4d-s42.md) | [0.816](cards/mass-lstm-slstm-s42.md) | [0.814](cards/mass-lstm-tcn-s42.md) | [0.823](cards/mass-lstm-tf-s42.md) |
| `mamba` | [0.822](cards/mass-mamba-gru-s42.md) | [0.825](cards/mass-mamba-mamba-s42.md) | – | – | – | – | – |
| `mlstm` | [0.823](cards/mass-mlstm-gru-s42.md) | – | [0.823](cards/mass-mlstm-mlstm-s42.md) | – | – | – | – |
| `patch` | [0.807](cards/mass-patch-gru-s42.md) | – | – | – | – | – | – |
| `patchbp` | [0.803](cards/mass-patchbp-gru-s42.md) | – | – | – | – | – | – |
| `rawcnn` | [0.810](cards/mass-rawcnn-gru-s42.md) | – | – | – | – | [0.811](cards/mass-rawcnn-tcn-s42.md) | – |
| `rawcnnbp` | [0.806](cards/mass-rawcnnbp-gru-s42.md) | – | – | – | – | – | – |
| `s4d` | [0.819](cards/mass-s4d-gru-s42.md) | – | – | [0.823](cards/mass-s4d-s4d-s42.md) | – | – | [0.816](cards/mass-s4d-tf-s42.md) |
| `slstm` | [0.821](cards/mass-slstm-gru-s42.md) | – | – | – | – | – | [0.826](cards/mass-slstm-tf-s42.md) |
| `tf` | [0.815](cards/mass-tf-gru-s42.md) | – | – | – | – | – | [0.818](cards/mass-tf-tf-s42.md) |

## SHHS visit 1 (`zoo/shhs/...`)

| epoch \ sequence | `gru` | `mamba` | `mlstm` | `s4d` | `slstm` | `tcn` | `tf` |
|---|---|---|---|---|---|---|---|
| `lstm` | [0.822](cards/shhs-lstm-gru-s42.md) | [0.822](cards/shhs-lstm-mamba-s42.md) | [0.822](cards/shhs-lstm-mlstm-s42.md) | [0.821](cards/shhs-lstm-s4d-s42.md) | [0.824](cards/shhs-lstm-slstm-s42.md) | [0.822](cards/shhs-lstm-tcn-s42.md) | [0.822](cards/shhs-lstm-tf-s42.md) |
| `mamba` | [0.826](cards/shhs-mamba-gru-s42.md) | [0.825](cards/shhs-mamba-mamba-s42.md) | – | – | – | – | – |
| `mlstm` | [0.824](cards/shhs-mlstm-gru-s42.md) | – | [0.826](cards/shhs-mlstm-mlstm-s42.md) | – | – | – | – |
| `patch` | [0.813](cards/shhs-patch-gru-s42.md) | – | – | – | – | – | – |
| `patchbp` | – | – | – | – | – | – | – |
| `rawcnn` | [0.818](cards/shhs-rawcnn-gru-s42.md) | – | – | – | – | [0.815](cards/shhs-rawcnn-tcn-s42.md) | – |
| `rawcnnbp` | – | – | – | – | – | – | – |
| `s4d` | [0.825](cards/shhs-s4d-gru-s42.md) | – | – | [0.826](cards/shhs-s4d-s4d-s42.md) | – | – | [0.824](cards/shhs-s4d-tf-s42.md) |
| `slstm` | [0.827](cards/shhs-slstm-gru-s42.md) | – | – | – | – | – | [0.827](cards/shhs-slstm-tf-s42.md) |
| `tf` | [0.825](cards/shhs-tf-gru-s42.md) | – | – | – | – | – | [0.826](cards/shhs-tf-tf-s42.md) |
