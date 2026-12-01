"""Small trainable models. Each adapter states its supported observation space."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CAPABILITIES = {
    "image_vae": {"family": "VAE", "modality": "image", "description": "28x28 convolutional VAE; Gaussian observation sigma=.05, clipped samples; latent representation available"},
    "image_gan": {"family": "GAN", "modality": "image", "description": "28x28 DCGAN with non-saturating BCE loss; unconditional"},
    "image_flow": {"family": "Normalizing Flow", "modality": "image", "description": "RealNVP on flattened dequantized pixels, logit transform and exact Jacobian; unconditional; no spatial inductive bias"},
    "image_diffusion": {"family": "Diffusion", "modality": "image", "description": "small convolutional DDPM, cosine noise schedule, epsilon prediction; unconditional; iterative sampling"},
    "count_nb_vae": {"family": "VAE", "modality": "counts", "description": "negative-binomial count VAE; gene dispersion; lognormal library-size sampling; unconditional"},
    "count_poisson_vae": {"family": "VAE", "modality": "counts", "description": "Poisson count VAE; simpler conditional variance assumption; lognormal library-size sampling; unconditional"},
}


def kl_normal(mu, logvar):
    return -.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()


class ImageDecoder(nn.Module):
    def __init__(self, latent, width, channels, final="sigmoid"):
        super().__init__()
        self.fc = nn.Linear(latent, width * 2 * 7 * 7)
        self.width = width
        self.net = nn.Sequential(nn.ConvTranspose2d(width*2, width, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(width, channels, 4, 2, 1))
        self.final = final

    def forward(self, z):
        x = self.net(F.relu(self.fc(z)).reshape(-1, self.width*2, 7, 7))
        return torch.sigmoid(x) if self.final == "sigmoid" else x


class ImageVAE(nn.Module):
    def __init__(self, shape, cfg, train):
        super().__init__()
        w, d, c = cfg["width"], cfg["latent_dim"], shape[0]
        self.encoder = nn.Sequential(nn.Conv2d(c, w, 4, 2, 1), nn.ReLU(), nn.Conv2d(w, 2*w, 4, 2, 1), nn.ReLU(), nn.Flatten())
        self.mu, self.lv = nn.Linear(2*w*7*7, d), nn.Linear(2*w*7*7, d)
        self.decoder, self.latent = ImageDecoder(d, w, c), d
        self.sigma = .05

    def loss(self, x, beta=1.):
        h = self.encoder(x)
        mu, lv = self.mu(h), self.lv(h).clamp(-12, 8)
        mean = self.decoder(mu + torch.randn_like(mu) * torch.exp(.5*lv))
        recon = (.5*((x-mean)/self.sigma).square() + math.log(self.sigma*math.sqrt(2*math.pi))).flatten(1).sum(1).mean()
        kl = kl_normal(mu, lv)
        return recon + beta*kl, {"observation_nll": recon.item(), "kl": kl.item()}

    def sample(self, n, device):
        mean = self.decoder(torch.randn(n, self.latent, device=device))
        return (mean + self.sigma*torch.randn_like(mean)).clamp(0, 1)


class CountVAE(nn.Module):
    def __init__(self, shape, cfg, train, nb=True):
        super().__init__()
        g, w, d = shape[0], cfg["width"], cfg["latent_dim"]
        self.encoder = nn.Sequential(nn.Linear(g, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU())
        self.mu, self.lv = nn.Linear(w, d), nn.Linear(w, d)
        self.decoder = nn.Sequential(nn.Linear(d, w), nn.ReLU(), nn.Linear(w, g))
        self.latent, self.nb = d, nb
        totals = np.maximum(train.sum(1), 1)
        self.register_buffer("lib_mean", torch.tensor(float(np.log(totals).mean())))
        self.register_buffer("lib_std", torch.tensor(float(np.log(totals).std())))
        freq = (train.sum(0)+1)/(train.sum()+g)
        with torch.no_grad():
            self.decoder[-1].bias.copy_(torch.tensor(np.log(freq), dtype=torch.float32))
        self.raw_theta = nn.Parameter(torch.full((g,), 2.)) if nb else None

    def distribution(self, z, library):
        mean = (F.softmax(self.decoder(z), dim=1)*library[:, None]).clamp_min(1e-5)
        if self.nb:
            theta = F.softplus(self.raw_theta).clamp_min(1e-4)
            return torch.distributions.NegativeBinomial(total_count=theta, logits=mean.log()-theta.log())
        return torch.distributions.Poisson(mean)

    def loss(self, x, beta=1.):
        library = x.sum(1).clamp_min(1)
        h = self.encoder(torch.log1p(x/library[:, None]*1e4))
        mu, lv = self.mu(h), self.lv(h).clamp(-12, 8)
        z = mu + torch.randn_like(mu)*torch.exp(.5*lv)
        nll = -self.distribution(z, library).log_prob(x).sum(1).mean()
        kl = kl_normal(mu, lv)
        return nll + beta*kl, {"observation_nll": nll.item(), "kl": kl.item()}

    def sample(self, n, device):
        z = torch.randn(n, self.latent, device=device)
        library = (self.lib_mean + self.lib_std*torch.randn(n, device=device)).exp()
        return self.distribution(z, library).sample()


class ImageGAN(nn.Module):
    def __init__(self, shape, cfg, train):
        super().__init__()
        w, d, c = cfg["width"], cfg["latent_dim"], shape[0]
        self.generator = ImageDecoder(d, w, c)
        self.discriminator = nn.Sequential(nn.Conv2d(c, w, 4, 2, 1), nn.LeakyReLU(.2),
            nn.Conv2d(w, w*2, 4, 2, 1), nn.LeakyReLU(.2), nn.Flatten(), nn.Linear(w*2*7*7, 1))
        self.latent = d

    def sample(self, n, device):
        return self.generator(torch.randn(n, self.latent, device=device))


class Coupling(nn.Module):
    def __init__(self, dim, width, parity):
        super().__init__()
        self.register_buffer("mask", ((torch.arange(dim)+parity) % 2).float())
        self.net = nn.Sequential(nn.Linear(dim, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2*dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, inverse=False):
        fixed = x*self.mask
        s, t = self.net(fixed).chunk(2, 1)
        s, t = 1.5*torch.tanh(s)*(1-self.mask), t*(1-self.mask)
        y = fixed + (1-self.mask)*((x-t)*torch.exp(-s) if inverse else x*torch.exp(s)+t)
        return y, (-s if inverse else s).sum(1)


class ImageFlow(nn.Module):
    def __init__(self, shape, cfg, train):
        super().__init__()
        self.shape, self.dim = shape, int(np.prod(shape))
        self.layers = nn.ModuleList([Coupling(self.dim, cfg["width"], i%2) for i in range(4)])

    def loss(self, x, beta=1.):
        # Uniform dequantization in [0,1), then bijective logit (no support squeeze).
        u = ((x.flatten(1)*255).round()+torch.rand_like(x.flatten(1)))/256
        u = u.clamp(1e-6, 1-1e-6)
        z = torch.logit(u)
        logdet = (-u.log()-torch.log1p(-u)).sum(1)
        for layer in self.layers:
            z, ld = layer(z)
            logdet = logdet+ld
        logp = -.5*(z.square()+math.log(2*math.pi)).sum(1)+logdet
        nll = (-logp+self.dim*math.log(256)).mean()/self.dim
        return nll, {"nll_nats_per_pixel_dimension": nll.item()}

    def sample(self, n, device):
        z = torch.randn(n, self.dim, device=device)
        for layer in reversed(self.layers):
            z, _ = layer(z, inverse=True)
        pixels = torch.floor(torch.sigmoid(z)*256).clamp(0,255)/255
        return pixels.reshape(n, *self.shape)


class ImageDiffusion(nn.Module):
    def __init__(self, shape, cfg, train):
        super().__init__()
        w, c, steps = cfg["width"], shape[0], 100
        self.shape, self.steps = shape, steps
        self.time = nn.Embedding(steps, w)
        self.in_conv = nn.Conv2d(c, w, 3, padding=1)
        self.net = nn.Sequential(nn.GroupNorm(4, w), nn.SiLU(), nn.Conv2d(w, w, 3, padding=1),
            nn.GroupNorm(4,w), nn.SiLU(), nn.Conv2d(w,c,3,padding=1))
        t = torch.linspace(0, steps, steps+1)/steps
        abar = torch.cos((t+.008)/1.008*math.pi/2).square()
        abar = abar/abar[0]
        beta = (1-abar[1:]/abar[:-1]).clamp(.0001,.999)
        alpha = 1-beta
        cumulative = torch.cumprod(alpha,0)
        prev = torch.cat([torch.ones(1), cumulative[:-1]])
        self.register_buffer("betas", beta)
        self.register_buffer("alphas", alpha)
        self.register_buffer("abar", cumulative)
        self.register_buffer("posterior_var", beta*(1-prev)/(1-cumulative))

    def predict(self, x, t):
        return self.net(self.in_conv(x)+self.time(t)[:,:,None,None])

    def loss(self, x, beta=1.):
        x = x*2-1
        t = torch.randint(self.steps, (len(x),), device=x.device)
        eps = torch.randn_like(x)
        a = self.abar[t][:,None,None,None]
        noisy = a.sqrt()*x+(1-a).sqrt()*eps
        loss = F.mse_loss(self.predict(noisy,t),eps)
        return loss, {"epsilon_mse": loss.item()}

    def sample(self, n, device):
        x = torch.randn(n,*self.shape,device=device)
        for i in reversed(range(self.steps)):
            eps = self.predict(x,torch.full((n,),i,device=device,dtype=torch.long))
            x0 = ((x-(1-self.abar[i]).sqrt()*eps)/self.abar[i].sqrt()).clamp(-1,1)
            prev = self.abar[i-1] if i else x.new_tensor(1.)
            mean = self.betas[i]*prev.sqrt()/(1-self.abar[i])*x0 + (1-prev)*self.alphas[i].sqrt()/(1-self.abar[i])*x
            x = mean + self.posterior_var[i].sqrt()*torch.randn_like(x) if i else mean
        return ((x+1)/2).clamp(0,1)


def build_model(key, shape, config, train):
    classes = {"image_vae": ImageVAE, "image_gan": ImageGAN, "image_flow": ImageFlow, "image_diffusion": ImageDiffusion}
    if key.startswith("count_"):
        return CountVAE(shape, config, train, nb=key == "count_nb_vae")
    return classes[key](shape, config, train)
