"""paper_models.py -- every model of the journal paper, by one short name."""
import torch
import torch.nn as nn

from student_configurable import build_student
from student_tinycnn import TinyCNNStudent

_CONFIGURABLE = {
    "mobilenet": dict(use_skips=False),
    "mobilenet_d05": dict(use_skips=False, decoder_width=0.5),
    "mobilenet_d20": dict(use_skips=False, decoder_width=2.0),
    "unet": dict(use_skips=True),
    "unet_d05": dict(use_skips=True, decoder_width=0.5),
    "unet_d20": dict(use_skips=True, decoder_width=2.0),
    "unet_aspp": dict(use_skips=True, bottleneck="aspp"),
}
MODELS = list(_CONFIGURABLE) + ["tinycnn", "mamba"]


def build_model(name):
    if name in _CONFIGURABLE:
        return build_student(**_CONFIGURABLE[name])
    if name == "tinycnn":
        return TinyCNNStudent(input_nc=4)
    if name == "mamba":
        from mamba_model import MambaDLocNet
        return MambaDLocNet(input_nc=4)
    raise KeyError(name)


def hook_features(model):
    """'deep' = last encoder stage (320 ch), 'mid' = stage before it (96 ch).
    Same two layers as Study C used on the MobileNet student."""
    feats = {}
    model.enc4.register_forward_hook(lambda m, i, o: feats.__setitem__("deep", o))
    model.enc3.register_forward_hook(lambda m, i, o: feats.__setitem__("mid", o))
    return feats


class DLocTeacher:
    """The original DLoc network (encoder + location decoder + consistency decoder)."""
    PARTS = ("encoder", "decoder", "offset_decoder")

    def __init__(self, work_dir, batch_size=16, epochs=50):
        from joint_model import Enc_2Dec_Network
        from modelADT import ModelADT
        from params_storage import params_fig10b_single_gpu as P
        P.opt_exp.batch_size, P.opt_exp.n_epochs = batch_size, epochs
        P.opt_exp.checkpoints_dir = P.opt_exp.results_dir = P.opt_exp.log_dir = work_dir
        self.parts = {}
        for name, opt in zip(self.PARTS, (P.opt_encoder, P.opt_decoder, P.opt_offset_decoder)):
            opt.batch_size, opt.n_epochs = batch_size, epochs
            opt.checkpoints_save_dir = opt.checkpoints_load_dir = work_dir
            opt.results_dir = opt.log_dir = work_dir
            m = ModelADT()
            m.initialize(opt)
            m.setup(opt)
            self.parts[name] = m
        self.joint = Enc_2Dec_Network()
        self.joint.initialize(P.opt_exp, *self.parts.values(), gpu_ids=["0"])

    @staticmethod
    def _bare(net):
        return net.module if isinstance(net, nn.DataParallel) else net

    def train_step(self, w, lbl, wo):
        self.joint.set_input(w, lbl, wo, shuffle_channel=False)
        self.joint.optimize_parameters()
        return float(self.parts["decoder"].loss.detach()), float(self.parts["offset_decoder"].loss.detach())

    def train(self):
        for m in self.parts.values():
            m.net.train()

    def eval(self):
        for m in self.parts.values():
            m.net.eval()

    @torch.no_grad()
    def signals(self, w):
        """(bottleneck, output heatmap) for a batch."""
        z = self.parts["encoder"].net(w)
        return z, self.parts["decoder"].net(z)

    def __call__(self, w):
        return self.signals(w)[1]

    def step_lr(self):
        for m in self.parts.values():
            for s in m.schedulers:
                s.step()

    def state(self):
        return {k: self._bare(m.net).state_dict() for k, m in self.parts.items()}

    def load(self, state):
        for k, m in self.parts.items():
            self._bare(m.net).load_state_dict(state[k])

    def optim_state(self):
        return {k: (m.optimizer.state_dict(), m.schedulers[0].state_dict()) for k, m in self.parts.items()}

    def load_optim(self, state):
        for k, m in self.parts.items():
            m.optimizer.load_state_dict(state[k][0])
            m.schedulers[0].load_state_dict(state[k][1])

    def n_params(self):
        return sum(p.numel() for m in self.parts.values() for p in m.net.parameters())
