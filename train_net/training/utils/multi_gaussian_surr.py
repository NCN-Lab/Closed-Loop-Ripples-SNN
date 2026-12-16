import torch
import math
import snntorch as snn
# Surrogate Function from Yin, Corradi, Bohté 2021

def gaussian(x, mu, sigma):
    return (1.0 / (sigma * math.sqrt(2 * math.pi))) * \
           torch.exp(-0.5 * ((x - mu) / sigma) ** 2)

def multi_gaussian_calculation(u_t, theta=0.0, sigma=0.5, h=0.15, s=2.0):
    """
    Multi-Gaussian surrogate gradient
    
    Args:
        u_t   : membrane potential (tensor)
        theta : threshold (ϑ)
        sigma : base Gaussian width
        h     : weight for negative components
        s     : scaling factor for side Gaussians
    
    Returns:
        surrogate gradient tensor
    """
    
    # Main Gaussian centered at threshold
    g_main = gaussian(u_t, theta, sigma)
    
    # Side Gaussians (negative contribution)
    g_pos = gaussian(u_t, sigma, s * sigma)
    g_neg = gaussian(u_t, -sigma, s * sigma)
    
    # Combine
    grad = (1 + h) * g_main - h * g_pos - h * g_neg
    
    return grad


class MultiGaussian(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input_,theta,sigma, h, s):
        ctx.save_for_backward(input_)
        ctx.slope = s
        ctx.h = h
        ctx.sigma = sigma
        ctx.theta = theta
        out = (input_ > 0).float()
        return out
    
    @staticmethod
    def backward(ctx, grad_output):
        (input_,) = ctx.saved_tensors
        surrogate_grad = multi_gaussian_calculation(input_, ctx.theta, ctx.sigma, ctx.h, ctx.slope)
        grad= grad_output * surrogate_grad
        return grad, None, None, None, None
    
def multi_gaussian_surrogate( theta=0.0, sigma=0.5, h=0.15, s=6.0):
    theta=theta
    sigma=sigma
    h=h
    s=s
    def inner(input_):
        return MultiGaussian.apply(input_, theta, sigma, h, s)
    
    return inner

