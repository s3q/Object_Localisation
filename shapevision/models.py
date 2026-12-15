"""One configurable CNN family for every experiment.

The default configuration is exactly the Localiser of baseline.py. Its layers are created in the
same order (conv 1-3, dense, class head, box head), so with the same torch seed the initial
weights, the outputs and the training steps are identical (checked in tests/test_models.py).

Model configuration keys (defaults = baseline):
  channels         filters per convolution block, e.g. [16, 32, 64]; every block ends with a 2x2 max-pool
  convs_per_block  number of 3x3 convolutions per block (1 = baseline)
  batchnorm        BatchNorm after every convolution (Ioffe & Szegedy, 2015); the conv bias is then dropped
  coordconv        two extra input channels with the x and y pixel coordinates in [-1, 1] (Liu et al., 2018)
  separable        depthwise-separable 3x3 convolutions in blocks 2, 3, ... (MobileNet; Howard et al., 2017)
  pool_grid        side g of the g x g average-pooled grid fed to the dense layer: 8 = no pooling
                   (baseline flatten of the 8x8 map), 4 or 2 = coarse grid, 1 = global average pooling
  hidden           width of the shared dense layer (0 = the heads read the pooled features directly)
  centre           'regress'    : centre from the dense layer, squashed by a sigmoid (baseline)
                   'softargmax' : centre = expected position over a heat map computed from the last
                                  block before its pooling (spatial soft-argmax; Levine et al., 2016)
  square           predict one size s and output w = h = s (the data always have w = h)
"""
import torch
import torch.nn as nn

IMAGE_SIZE = 64
DEFAULT_MODEL = {'channels': [16, 32, 64], 'convs_per_block': 1, 'batchnorm': False, 'coordconv': False,
                 'separable': False, 'pool_grid': 8, 'hidden': 128, 'centre': 'regress', 'square': False}


def model_config(cfg=None):
    """Defaults + the given keys; unknown keys are an error (protects against typos in configs)."""
    unknown = set(cfg or {}) - set(DEFAULT_MODEL)
    if unknown:
        raise KeyError(f'unknown model option(s): {sorted(unknown)}')
    out = dict(DEFAULT_MODEL)
    out.update(cfg or {})
    return out


def conv_layers(cin, cout, separable, batchnorm):
    """3x3 convolution (+ BatchNorm) + ReLU. Separable: depthwise 3x3 then pointwise 1x1."""
    if separable:
        layers = [nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=not batchnorm)]
        if batchnorm:
            layers.append(nn.BatchNorm2d(cin))
        layers += [nn.ReLU(), nn.Conv2d(cin, cout, 1, bias=not batchnorm)]
    else:
        layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=not batchnorm)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.ReLU())
    return layers


class Localiser(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        c = self.cfg = model_config(cfg)
        nblocks = len(c['channels'])
        cin = 3 if c['coordconv'] else 1
        blocks = []
        for i, cout in enumerate(c['channels']):
            layers = []
            for _ in range(c['convs_per_block']):
                layers += conv_layers(cin, cout, separable=c['separable'] and i > 0, batchnorm=c['batchnorm'])
                cin = cout
            blocks.append(nn.Sequential(*layers))
        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.MaxPool2d(2)

        self.feat_size = IMAGE_SIZE // 2 ** nblocks                      # 8 for three blocks
        g = c['pool_grid']
        if self.feat_size % g:
            raise ValueError(f'pool_grid {g} must divide the final feature size {self.feat_size}')
        self.reduce = nn.Identity() if g == self.feat_size else nn.AdaptiveAvgPool2d(g)
        n_in = cin * g * g
        self.dense = nn.Sequential(nn.Linear(n_in, c['hidden']), nn.ReLU()) if c['hidden'] else nn.Identity()
        n_feat = c['hidden'] or n_in
        self.cls = nn.Linear(n_feat, 3)                                   # class scores
        n_size = 1 if c['square'] else 2
        self.softargmax = c['centre'] == 'softargmax'
        self.box = nn.Linear(n_feat, n_size if self.softargmax else 2 + n_size)
        if self.softargmax:                                               # heat map on the last block, before its pool
            self.heat = nn.Conv2d(cin, 1, 1)
            r = 2 * self.feat_size                                        # 16 x 16 for three blocks
            centres = ((torch.arange(r) + 0.5) * (IMAGE_SIZE / r) - 0.5) / IMAGE_SIZE   # cell centre, in label units
            self.register_buffer('grid_x', centres.repeat(r), persistent=False)          # x varies fastest
            self.register_buffer('grid_y', centres.repeat_interleave(r), persistent=False)
        if c['coordconv']:
            lin = torch.linspace(-1, 1, IMAGE_SIZE)
            coords = torch.stack([lin.expand(IMAGE_SIZE, -1), lin[:, None].expand(-1, IMAGE_SIZE)])
            self.register_buffer('coords', coords[None], persistent=False)                # (1, 2, 64, 64): x, y

    def forward(self, x):
        if self.cfg['coordconv']:
            x = torch.cat([x, self.coords.expand(x.shape[0], -1, -1, -1)], 1)
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == last and self.softargmax:
                pre_pool = x
            x = self.pool(x)
        h = self.dense(torch.flatten(self.reduce(x), 1))
        logits = self.cls(h)
        out = torch.sigmoid(self.box(h))
        if not self.softargmax and not self.cfg['square']:
            return logits, out                                            # baseline path: (xc, yc, w, h)
        if self.softargmax:
            p = torch.softmax(torch.flatten(self.heat(pre_pool), 1), 1)   # weights over the heat-map cells
            xy = torch.stack([(p * self.grid_x).sum(1), (p * self.grid_y).sum(1)], 1)
            size = out
        else:
            xy, size = out[:, :2], out[:, 2:]
        if self.cfg['square']:
            size = torch.cat([size, size], 1)
        return logits, torch.cat([xy, size], 1)


def build_model(cfg=None):
    return Localiser(cfg)


def count_parameters(model):
    """All parameters (all are trainable), counted as in baseline.py."""
    return sum(p.numel() for p in model.parameters())


def load_model(path, device='cpu'):
    """Load a model.pt written by train.py: {'model_cfg', 'state_dict', ...} -> model in eval mode."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt['model_cfg']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt
