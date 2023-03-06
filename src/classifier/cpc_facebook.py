import torch
import torch.nn as nn
import torch.nn.functional as F


def load_cpc_features(state_dict):

    config = state_dict["config"]
    weights = state_dict["weights"]
    encoder = CPCEncoder(config["hiddenEncoder"])
    ar_net = CPCAR(config["hiddenEncoder"], config["hiddenGar"], False,
                   config["nLevelsGRU"])

    model = CPCModel(encoder, ar_net)
    model.load_state_dict(weights, strict=False)
    output = FeatureModule(model, False)
    output.config = config
    return output


class ChannelNorm(nn.Module):

    def __init__(self,
                 numFeatures,
                 epsilon=1e-05,
                 affine=True):

        super(ChannelNorm, self).__init__()
        if affine:
            self.weight = nn.parameter.Parameter(
                torch.Tensor(1, numFeatures, 1))
            self.bias = nn.parameter.Parameter(torch.Tensor(1, numFeatures, 1))
        else:
            self.weight = None
            self.bias = None
        self.epsilon = epsilon
        self.p = 0
        self.affine = affine
        self.reset_parameters()

    def reset_parameters(self):
        if self.affine:
            torch.nn.init.ones_(self.weight)
            torch.nn.init.zeros_(self.bias)

    def forward(self, x):

        cumMean = x.mean(dim=1, keepdim=True)
        cumVar = x.var(dim=1, keepdim=True)
        x = (x - cumMean)*torch.rsqrt(cumVar + self.epsilon)

        if self.weight is not None:
            x = x * self.weight + self.bias
        return x


class CPCEncoder(nn.Module):

    def __init__(self,
                 sizeHidden=512):

        super(CPCEncoder, self).__init__()
        normLayer = ChannelNorm

        self.conv0 = nn.Conv1d(1, sizeHidden, 10, stride=5, padding=3)
        self.batchNorm0 = normLayer(sizeHidden)
        self.conv1 = nn.Conv1d(sizeHidden, sizeHidden, 8, stride=4, padding=2)
        self.batchNorm1 = normLayer(sizeHidden)
        self.conv2 = nn.Conv1d(sizeHidden, sizeHidden, 4,
                               stride=2, padding=1)
        self.batchNorm2 = normLayer(sizeHidden)
        self.conv3 = nn.Conv1d(sizeHidden, sizeHidden, 4, stride=2, padding=1)
        self.batchNorm3 = normLayer(sizeHidden)
        self.conv4 = nn.Conv1d(sizeHidden, sizeHidden, 4, stride=2, padding=1)
        self.batchNorm4 = normLayer(sizeHidden)
        self.DOWNSAMPLING = 160

    def getDimOutput(self):
        return self.conv4.out_channels

    def forward(self, x):
        x = F.relu(self.batchNorm0(self.conv0(x)))
        x = F.relu(self.batchNorm1(self.conv1(x)))
        x = F.relu(self.batchNorm2(self.conv2(x)))
        x = F.relu(self.batchNorm3(self.conv3(x)))
        x = F.relu(self.batchNorm4(self.conv4(x)))
        return x


class CPCAR(nn.Module):

    def __init__(self,
                 dimEncoded,
                 dimOutput,
                 keepHidden,
                 nLevelsGRU):

        super(CPCAR, self).__init__()
        self.baseNet = nn.LSTM(dimEncoded, dimOutput,
                               num_layers=nLevelsGRU, batch_first=True)
        self.hidden = None
        self.keepHidden = keepHidden

    def getDimOutput(self):
        return self.baseNet.hidden_size

    def forward(self, x):

        try:
            self.baseNet.flatten_parameters()
        except RuntimeError:
            pass
        x, h = self.baseNet(x, self.hidden)
        if self.keepHidden:
            if isinstance(h, tuple):
                self.hidden = tuple(x.detach() for x in h)
            else:
                self.hidden = h.detach()
        return x


class CPCModel(nn.Module):

    def __init__(self,
                 encoder,
                 AR):

        super(CPCModel, self).__init__()
        self.gEncoder = encoder
        self.gAR = AR

    def forward(self, batchData):
        encodedData = self.gEncoder(batchData).permute(0, 2, 1)
        cFeature = self.gAR(encodedData)
        return encodedData, cFeature


def load_cpc_features(state_dict):

    config = state_dict["config"]
    weights = state_dict["weights"]
    encoder = CPCEncoder(config["hiddenEncoder"])
    ar_net = CPCAR(config["hiddenEncoder"], config["hiddenGar"], False,
                   config["nLevelsGRU"])

    model = CPCModel(encoder, ar_net)
    model.load_state_dict(weights, strict=False)
    output = FeatureModule(model, False)
    output.config = config
    return output


class FeatureModule(torch.nn.Module):
    r"""
    A simpler interface to handle CPC models. Useful for a smooth workflow when
    working with CPC trained features.
    """

    def __init__(self, featureMaker, 
                 normalize=True):
        super(FeatureModule, self).__init__()
        self.model = featureMaker
        self.normalize = normalize
        self.config = None
        self.cuda()

    def forward(self, batch_data):
        # Input Size : BatchSize x 1 x SeqSize
        # Feature size: BatchSize x SeqSize x ChannelSize
        if self.is_cuda:
            batch_data = batch_data.cuda()
        encodedData, cFeature = self.model(batch_data)

        if self.normalize:
            mean = cFeature.mean(dim=1, keepdim=True)
            var = cFeature.var(dim=1, keepdim=True)
            cFeature = (cFeature - mean) / torch.sqrt(var + 1e-08)

            mean = encodedData.mean(dim=1, keepdim=True)
            var = encodedData.var(dim=1, keepdim=True)
            encodedData = (encodedData - mean) / torch.sqrt(var + 1e-08)
        return encodedData, cFeature

    def cuda(self):
        self.is_cuda = True
        super(FeatureModule, self).cuda()

    def cpu(self):
        self.is_cuda = False
        super(FeatureModule, self).cuda()

    def get_output_dim(self):
        if self.get_encoded:
            return self.config["hiddenEncoder"]
        return self.config["hiddenGar"]

