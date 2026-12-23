"""Shared complex scattering factors at EXAFS path vertices."""

import numpy as np
import torch

from pace_net.modules.spectrum_path import path_geometry_records


def path_vertex_moments(records, k_grid, device="cpu"):
    """Fixed, reversal-symmetric Legendre products for one structure."""
    grid = torch.as_tensor(k_grid, device=device)
    radius = torch.linspace(0, 9, 256, dtype=grid.dtype, device=device)
    phase = 2 * radius[:, None] * grid[None]
    carrier = torch.stack((phase.sin(), phase.cos()), dim=1)
    moments = []
    for leg, groups in ((0, (None,)), (1, (False, True))):
        record = records[leg]
        x = torch.as_tensor(record["x"], device=device).double()
        weight = torch.as_tensor(record["weight"], device=device)
        node = torch.as_tensor(record["node"], device=device).long()
        fraction = torch.as_tensor(record["fraction"], device=device)
        if leg == 0:
            a, b, c = x.unbind(1)
            mu = ((c*c-a*a-b*b)/(2*a*b), (a*a-b*b-c*c)/(2*b*c))
            ca = (a*a+c*c-b*b)/(2*a*c)
        else:
            a, b, c, d, e, f = x.unbind(1)
            mu = ((e*e-a*a-b*b)/(2*a*b),
                  (f*f-b*b-c*c)/(2*b*c),
                  (e*e-c*c-d*d)/(2*c*d))
            ca = (a*a+d*d-f*f)/(2*a*d)
        p = [torch.stack((torch.ones_like(v), v.clamp(-1, 1),
                          (3*v.clamp(-1, 1).square()-1)/2), dim=1).float()
             for v in mu]
        if leg == 0:
            terms = 0.5 * (torch.einsum("na,nb->nab", p[0], p[1])
                           + torch.einsum("na,nb->nab", p[1], p[0]))
        else:
            terms = 0.5 * (torch.einsum("na,nb,nc->nabc", *p)
                           + torch.einsum("na,nb,nc->nabc", p[2], p[1], p[0]))
        terms = terms.reshape(len(x), -1) * (weight * ca.float())[:, None]
        for revisit in groups:
            selected = torch.ones(len(x), dtype=torch.bool, device=device) if revisit is None else (x[:, 4] == 0) == revisit
            values = terms[selected]
            left = node[selected]
            part = fraction[selected]
            histogram = torch.zeros((terms.shape[1], 256), dtype=grid.dtype, device=device)
            histogram.index_add_(1, left, (values * (1-part)[:, None]).T.to(grid.dtype))
            histogram.index_add_(1, left+1, (values * part[:, None]).T.to(grid.dtype))
            moments.append(torch.einsum("ou,uqk->oqk", histogram, carrier))
    return torch.cat(moments, dim=0)


class PathVertexKernel(torch.nn.Module):
    def __init__(self, k_grid, scales):
        super().__init__()
        grid = torch.as_tensor(k_grid)
        initial = grid.new_zeros((2, 3, 2, 16))
        initial[:, :, 0, :] = grid.new_tensor((1.0, 0.5, 0.25))[None, :, None]
        self.vertex = torch.nn.Parameter(initial)
        self.coefficients = torch.nn.Parameter(grid.new_zeros((2, 2, 16)))
        self.register_buffer("scales", torch.as_tensor(scales, dtype=grid.dtype).reshape(2, 2, 16))
        self.register_buffer("k_grid", grid.detach().clone())
        controls = torch.linspace(0, 10, 16, dtype=grid.dtype, device=grid.device)
        self.register_buffer("interpolation", (1-(grid[None]-controls[:, None]).abs()/(10/15)).clamp_min(0))

    def encode(self, data):
        positions = data["positions"].detach().cpu().numpy()
        batches = data["batch"].detach().cpu().numpy()
        absorbers = data["absorber_index"].detach().cpu().numpy()
        result = []
        for batch_index, absorber in enumerate(absorbers):
            atom_indices = np.flatnonzero(batches == batch_index)
            records = path_geometry_records(positions[atom_indices], int(np.searchsorted(atom_indices, absorber)))
            result.append(path_vertex_moments(records, self.k_grid, self.coefficients.device))
        return torch.stack(result)

    def directions(self, moments):
        u = torch.complex(self.vertex[:, :, 0] @ self.interpolation,
                          self.vertex[:, :, 1] @ self.interpolation)
        ordinary = u[1]
        t3 = torch.einsum("ak,bk->abk", ordinary, ordinary).reshape(9, -1)
        t4 = torch.einsum("ak,bk,ck->abck", ordinary, ordinary, ordinary).reshape(27, -1)
        t40 = torch.einsum("ak,bk,ck->abck", ordinary, u[0], ordinary).reshape(27, -1)
        factors = torch.cat((t3, t4, t40))
        g = torch.complex(moments[:, :, 1], moments[:, :, 0])
        z3 = torch.einsum("ok,bok->bk", factors[:9], g[:, :9])
        z4 = torch.einsum("ok,bok->bk", factors[9:], g[:, 9:])
        z = torch.stack((z3, z4), dim=1)
        k = self.interpolation
        return torch.stack((z.imag[:, :, None, :] * k[None, None],
                            z.real[:, :, None, :] * k[None, None]), dim=2).reshape(len(z), 64, -1)

    def forward(self, moments):
        return torch.einsum("bak,a->bk", self.directions(moments),
                            (self.coefficients / self.scales).reshape(-1))
