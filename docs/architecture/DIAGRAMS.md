# Architecture diagrams

Generated automatically from `src/` by the *Class diagram* workflow. Do not edit by hand.

Last update: commit `5994f3d`.

## packages — physioex_zoo

```mermaid
classDiagram
  class physioex_zoo {
  }
  class blocks {
  }
  class channel {
  }
  class cli {
  }
  class data {
  }
  class evaluate {
  }
  class foundation {
  }
  class base {
  }
  class bendr {
  }
  class biot {
  }
  class cbramod {
  }
  class channel_mapping {
  }
  class checkpoints {
  }
  class input {
  }
  class labram {
  }
  class neurolm {
  }
  class preproc {
  }
  class registry {
  }
  class reve {
  }
  class sjepa {
  }
  class sleepfm {
  }
  class tfc {
  }
  class fusion {
  }
  class layers {
  }
  class lrp {
  }
  class pretrained {
  }
  class recipes {
  }
  class common {
  }
  class data {
  }
  class equivalence {
  }
  class reference {
  }
  class s1 {
  }
  class s2 {
  }
  class s3 {
  }
  class wholenight {
  }
  class registry {
  }
  class runs {
  }
  channel --> blocks
  channel --> layers
  cli --> physioex_zoo
  cli --> data
  cli --> fusion
  cli --> recipes
  cli --> data
  cli --> registry
  data --> physioex_zoo
  data --> pretrained
  data --> registry
  evaluate --> data
  foundation --> base
  foundation --> input
  foundation --> registry
  bendr --> base
  bendr --> checkpoints
  bendr --> preproc
  biot --> base
  biot --> checkpoints
  biot --> preproc
  cbramod --> base
  cbramod --> checkpoints
  cbramod --> preproc
  labram --> base
  labram --> checkpoints
  labram --> preproc
  neurolm --> base
  neurolm --> checkpoints
  neurolm --> preproc
  registry --> checkpoints
  reve --> base
  reve --> checkpoints
  reve --> preproc
  sjepa --> base
  sjepa --> checkpoints
  sjepa --> preproc
  sleepfm --> base
  sleepfm --> checkpoints
  sleepfm --> preproc
  tfc --> base
  tfc --> checkpoints
  fusion --> blocks
  fusion --> channel
  fusion --> layers
  lrp --> layers
  pretrained --> physioex_zoo
  pretrained --> registry
  recipes --> common
  recipes --> s1
  recipes --> s2
  recipes --> s3
  recipes --> wholenight
  data --> data
  equivalence --> fusion
  equivalence --> recipes
  equivalence --> common
  equivalence --> reference
  equivalence --> s1
  equivalence --> s2
  equivalence --> s3
  reference --> fusion
  s1 --> common
  s2 --> fusion
  s2 --> common
  s3 --> s2
  wholenight --> fusion
  wholenight --> common
  registry --> channel
  registry --> registry
  registry --> fusion
  registry --> pretrained
```

## classes — physioex_zoo

```mermaid
classDiagram
  class AttentionLayer {
    W_omega
    b_omega
    u_omega
    forward(x, r_alphas)
  }
  class AttentionPooling {
    attention
    forward(x)
  }
  class AttentionPooling {
    transformer_layer
    forward(x: torch.Tensor, key_padding_mask: torch.Tensor | None) torch.Tensor
  }
  class BENDREncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
  }
  class BIOTEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
  }
  class Block {
    attn
    ln_1
    ln_2
    mlp
    forward(x, mask)
  }
  class CBraModEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
  }
  class CLIError {
  }
  class CausalSelfAttention {
    attn_dropout
    c_attn
    c_proj
    dropout
    n_embd
    n_head
    resid_dropout
    forward(x, mask)
  }
  class ChannelNet {
    attention
    bins
    clf
    dim : int
    e_drop
    e_norm
    epoch_rnn
    filterbank
    frontend
    modality : str
    n_epoch_blocks : int
    n_seq_blocks : int
    seq_rnn
    drop_e(e)
    drop_epoch(h)
    drop_seq(q)
    epoch_block(i: int, h: torch.Tensor)
    forward(x: torch.Tensor, offset_db: Optional[torch.Tensor])
    head(q)
    pool(h: torch.Tensor, B: int, L: int)
    seq_block(i: int, q: torch.Tensor)
    seq_start(e)
    stem(x: torch.Tensor, offset_db: Optional[torch.Tensor])
  }
  class CheckpointSource {
    filenames : List[str]
    github_internal_path : str
    is_directory : bool
    local_filename : str
    raw_urls : List[str]
    repo_id : str
    required_files : List[str]
    revision : str
    sha256 : str
    source_type : str
  }
  class ConvBlock {
    conv
    drop
    norm
    pw
    forward(x)
  }
  class CrossConnection {
    W
    g
    hook
    mods : list
    pairs
    forward(h: Dict[str, torch.Tensor], send: Optional[Dict[str, torch.Tensor]], enabled: bool) Dict[str, torch.Tensor]
    gates() Dict[str, float]
  }
  class DeformableFilterbank {
    last_shift : Optional[torch.Tensor]
    log_sigma
    max_shift : float
    mu
    shift
    forward(P: torch.Tensor, xlog: torch.Tensor) torch.Tensor
  }
  class EpochTransformer {
    attention_pool
    d_model : int
    encoder
    freq_dim : int
    in_chan : int
    pe
    forward(x)
  }
  class FMSpec {
    card_url : str
    cls : str
    license : str
    module : str
    name : str
    reference : str
  }
  class FoundationEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : Optional[float]
    embedding_dim
    encoder
    in_chan : int
    encode(x: torch.Tensor) torch.Tensor
    forward(x: torch.Tensor) torch.Tensor
  }
  class GradHook {
    lam : float
    mode : str
    forward(x)
  }
  class LaBraMEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
    encoder
    fc_norm : NoneType
  }
  class LayerNorm {
    bias : NoneType
    weight
    forward(input_tensor)
  }
  class MLP {
    c_fc
    c_proj
    dropout
    gelu
    forward(x)
  }
  class MLSTMBlock {
    b
    drop
    f
    norm
    forward(x)
  }
  class MLSTMMixer {
    H : int
    conv
    down
    fgate
    gn
    igate
    k
    q
    skip
    up
    v
    forward(x)
  }
  class MambaBlock {
    b
    drop
    f
    norm
    forward(x)
  }
  class MambaMixer {
    A_log
    D
    E : int
    N : int
    conv
    dt_proj
    dt_rank
    in_proj
    out_proj
    x_proj
    forward(x)
    ssm(x)
  }
  class MultiChannelNet {
    branches
    conn
    disabled : set
    frozen_branches : bool
    fused
    mods
    n_gru
    n_lstm
    seq_len : int
    sites : list
    branch_parameters()
    forward(x: Dict[str, torch.Tensor], offset_db: Optional[Dict[str, torch.Tensor]], occlude: Optional[Dict[str, torch.Tensor]])
    gates() Dict[str, Dict[str, float]]
    new_parameters()
    train(mode: bool)
  }
  class MultiChannelStager {
    input_spec
    n_classes : int
    needs_lengths : bool
    seq_len : NoneType
    stage(batch) torch.Tensor
  }
  class MultiNight {
    dataset : str
    offset_db : dict[str, float]
    subject : str
    x : dict[str, np.ndarray]
    y : ndarray
  }
  class MultiNight {
    dataset : str
    offset_db : dict
    subject : str
    x : dict
    y : ndarray
  }
  class MultiNightDataset {
    chunks : list
    nights : list[MultiNight]
  }
  class MultiSequenceDataset {
    L : int
    nights
    windows : list
  }
  class MultimodalRecipe {
    aux : float
    loss_fn
    lr_branch : NoneType
    lr_new : float
    mods : list
    probs : NoneType
    sites : list
    stage : str
    eval_variants()
    forward(model, batch, variant)
    loss(outputs, batch)
    on_batch(batch, step)
    on_validation(model, metrics, state) dict[str, Any]
    param_groups(model)
    predictions(outputs, batch, variant)
  }
  class NTConfig {
    bias : bool
    block_size : int
    dropout : float
    in_chans : int
    init_scale : float
    n_embd : int
    n_head : int
    n_layer : int
    num_classes : int
    out_chans : int
    patch_size : int
    use_mean_pooling : bool
  }
  class NeuralTransformer {
    blocks
    fc_norm : NoneType
    head
    norm
    patch_embed
    pos_drop
    pos_embed
    time_embed
    fix_init_weight()
    forward_features(x, input_chans, input_times, mask, return_all_tokens)
  }
  class NeuroLMEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
  }
  class Night {
    dataset : str
    fs : float
    offset_db : float
    subject : str
    x : ndarray
    y : ndarray
  }
  class NightDataset {
    chunks : list[tuple[int, int, int]]
    lengths : list[int]
    max_len : NoneType
    nights
  }
  class NightHead {
    c
    norms
    rnns
    forward(z, lengths)
  }
  class PatchStem {
    proj
    forward(x)
  }
  class PositionalEncoding {
    forward(x)
  }
  class PositionalEncoding {
    forward(x: torch.Tensor) torch.Tensor
  }
  class REVEEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
  }
  class RNNBlock {
    norm
    rnn
    forward(x)
  }
  class RandomOffsetSequences {
    L : int
    max_shift : int
    nights
    seed : int
    windows : list[tuple[int, int]]
    set_epoch(k: int)
  }
  class RawMultiScaleStem {
    convs
    frame
    forward(x)
  }
  class S1Recipe {
    class_weights : torch.Tensor | None
    loss_fn
    lstm_input_wd : NoneType
    wd : float
    eval_variants()
    forward(model, batch, variant)
    loss(outputs, batch)
    on_batch(batch, step)
    param_groups(model)
    predictions(outputs, batch, variant)
  }
  class S2Recipe {
    stage : str
  }
  class S3Recipe {
    l2sp : float
    stage : str
    theta0 : dict[str, torch.Tensor] | None
    load_state_dict(d)
    param_groups(model)
    regularizer(model)
    state_dict()
  }
  class S4DBlock {
    D
    drop
    kb
    kf
    norm
    out
    forward(x)
    mix(x)
  }
  class S4DKernel {
    A_imag
    C
    log_A_real
    log_dt
    discrete()
    forward(T: int) torch.Tensor
  }
  class SJEEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
  }
  class SLSTMBlock {
    b
    drop
    f
    ffn_down
    ffn_up
    n0
    norm
    proj
    forward(x)
  }
  class SLSTMCell {
    Hd : int
    R
    W
    nh : int
    forward(x)
  }
  class SeqStack {
    norms
    rnns
    forward(q, lengths)
  }
  class SequenceDataset {
    L : int
    nights
    windows : list[tuple[int, int]]
  }
  class SequenceTransformer {
    encoder
    pe
    forward(x)
  }
  class SetTransformer {
    layer_norm
    patch_embedding
    positional_encoding
    spatial_pooling
    temporal_pooling
    transformer_encoder
    forward(x: torch.Tensor, mask: torch.Tensor) tuple[torch.Tensor, torch.Tensor]
  }
  class SingleChannelStager {
    input_spec
    n_classes : int
    seq_len : NoneType
    stage(batch) torch.Tensor
  }
  class SleepFMEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
  }
  class SleepTransformer {
    classifier
    d_model : int
    epoch_encoder
    in_chan : int
    n_classes : int
    sequence_encoder
    encode(x)
    forward(x)
  }
  class SleepTransformerChannel {
    dim : int
    frontend
    modality : str
    n_epoch_blocks : int
    n_seq_blocks : int
    net
    drop_e(e)
    drop_epoch(h)
    drop_seq(q)
    epoch_block(i: int, h: torch.Tensor)
    forward(x: torch.Tensor, offset_db: Optional[torch.Tensor])
    head(q: torch.Tensor)
    pool(h: torch.Tensor, B: int, L: int)
    seq_block(i: int, q: torch.Tensor)
    seq_start(e)
    stem(x: torch.Tensor, offset_db: Optional[torch.Tensor])
  }
  class SpectralFrontend {
    forward(x: torch.Tensor) torch.Tensor
  }
  class SplitRNN {
    drop
    norms
    prefix : str
    rnns
    forward(x: torch.Tensor, out: Dict[str, torch.Tensor]) torch.Tensor
  }
  class StackedView {
    model
    offset_db : dict
    encode(x: torch.Tensor) torch.Tensor
    forward(x: torch.Tensor) torch.Tensor
  }
  class StaticFilterbank {
    W
    forward(P: torch.Tensor, xlog: Optional[torch.Tensor]) torch.Tensor
    weights() torch.Tensor
  }
  class TFC {
    projector_f
    projector_t
    transformer_encoder_f
    transformer_encoder_t
    forward(x_time: torch.Tensor, x_freq: torch.Tensor)
  }
  class TFCConfig {
    dim_feedforward_mult : int
    input_channels : int
    nhead : int
    num_layers : int
    proj_hidden : int
    proj_out : int
    ts_length_aligned : int
  }
  class TFCEncoder {
    CHANNEL_STRATEGY : str
    MODEL_NAME : str
    NATIVE_FS : float
  }
  class TemporalConv {
    conv1
    conv2
    conv3
    gelu1
    gelu2
    gelu3
    l
    norm1
    norm2
    norm3
    forward(x)
  }
  class Tokenizer {
    input_size : int
    output_size : int
    tokenizer
    forward(x: torch.Tensor) torch.Tensor
  }
  class TransformerBlock {
    layer
    forward(x)
  }
  class WholeNightNet {
    disabled
    extra
    freeze_seq : bool
    gain
    loops : int
    mm
    mods
    night : NoneType
    tied : bool
    epoch_level(x, offset_db, occlude)
    forward(x: Dict[str, torch.Tensor], offset_db, occlude, lengths: Optional[torch.Tensor])
    gain_parameters()
    head_parameters()
    seq_parameters()
    train(mode: bool)
  }
  class WholeNightRecipe {
    aux : float
    deep_sup : float
    loss_fn
    lr_gain : NoneType
    lr_head : float
    lr_seq : float
    mods : list
    packed : bool
    probs : NoneType
    eval_variants()
    forward(model, batch, variant)
    loss(outputs, batch)
    on_batch(batch, step)
    param_groups(model)
    predictions(outputs, batch, variant)
    progress(batch) int
  }
  class WholeNightStager {
    needs_lengths : bool
    stage(batch) torch.Tensor
  }
  class ZooChannel {
    attention
    bins
    clf
    d : int
    dim : int
    drop
    e_norm
    epoch_blocks
    epoch_kind : str
    filterbank
    frontend
    in_proj
    modality : str
    n_epoch_blocks : int
    n_seq_blocks : int
    pe_epoch
    pe_seq
    raw_stem
    seq_blocks
    seq_kind : str
    seq_len : int
    drop_e(e)
    drop_epoch(h)
    drop_seq(q)
    epoch_block(i: int, h: torch.Tensor)
    forward(x: torch.Tensor, offset_db: Optional[torch.Tensor])
    head(q)
    pool(h: torch.Tensor, B: int, L: int)
    seq_block(i: int, q: torch.Tensor)
    seq_start(e)
    stem(x: torch.Tensor, offset_db: Optional[torch.Tensor])
  }
  class _GradReverse {
    backward(ctx, g)
    forward(ctx, x, lam)
  }
  ChannelNet --|> SingleChannelStager
  SleepTransformerChannel --|> SingleChannelStager
  ZooChannel --|> SingleChannelStager
  BENDREncoder --|> FoundationEncoder
  BIOTEncoder --|> FoundationEncoder
  CBraModEncoder --|> FoundationEncoder
  LaBraMEncoder --|> FoundationEncoder
  NeuroLMEncoder --|> FoundationEncoder
  REVEEncoder --|> FoundationEncoder
  SJEEncoder --|> FoundationEncoder
  SleepFMEncoder --|> FoundationEncoder
  TFCEncoder --|> FoundationEncoder
  MultiChannelNet --|> MultiChannelStager
  WholeNightNet --|> WholeNightStager
  WholeNightStager --|> MultiChannelStager
  S2Recipe --|> MultimodalRecipe
  S3Recipe --|> MultimodalRecipe
  MLSTMBlock --> MLSTMMixer : f
  MLSTMBlock --> MLSTMMixer : b
  MambaBlock --> MambaMixer : f
  MambaBlock --> MambaMixer : b
  S4DBlock --> S4DKernel : kf
  S4DBlock --> S4DKernel : kb
  SLSTMBlock --> SLSTMCell : f
  SLSTMBlock --> SLSTMCell : b
  NeuralTransformer --> TemporalConv : patch_embed
  WholeNightNet --> NightHead : night
  DeformableFilterbank --* ChannelNet : filterbank
  GradHook --* CrossConnection : hook
  PatchStem --* ZooChannel : raw_stem
  RawMultiScaleStem --* ZooChannel : raw_stem
  SpectralFrontend --* ChannelNet : frontend
  SpectralFrontend --* SleepTransformerChannel : frontend
  SpectralFrontend --* ZooChannel : frontend
  SplitRNN --* ChannelNet : epoch_rnn
  SplitRNN --* ChannelNet : seq_rnn
  StaticFilterbank --* ChannelNet : filterbank
  StaticFilterbank --* ZooChannel : filterbank
  CausalSelfAttention --* Block : attn
  LayerNorm --* Block : ln_1
  LayerNorm --* Block : ln_2
  MLP --* Block : mlp
  AttentionPooling --* SetTransformer : spatial_pooling
  AttentionPooling --* SetTransformer : temporal_pooling
  PositionalEncoding --* SetTransformer : positional_encoding
  Tokenizer --* SetTransformer : patch_embedding
  AttentionLayer --* ChannelNet : attention
  AttentionLayer --* ZooChannel : attention
  AttentionPooling --* EpochTransformer : attention_pool
  EpochTransformer --* SleepTransformer : epoch_encoder
  PositionalEncoding --* ZooChannel : pe_epoch
  PositionalEncoding --* ZooChannel : pe_seq
  PositionalEncoding --* EpochTransformer : pe
  PositionalEncoding --* SequenceTransformer : pe
  SequenceTransformer --* SleepTransformer : sequence_encoder
  SleepTransformer --* SleepTransformerChannel : net
  MultiChannelNet --o WholeNightNet : mm
  MultiNight --o MultiNightDataset : nights
```
