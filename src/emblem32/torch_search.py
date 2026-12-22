"""The torch engine: a batched evolutionary search per layer, then gradient polish.

For each layer, a large random population is scored in one pass, the best survive
and are mutated for some rounds, and the winner is nudged by a few gradient steps.
Every layer is scored again with the reference rasterizer before it is kept, so the
template describes what the editor would draw. The finished stack is then polished
as a whole. Outline-only shapes are left to the final CPU refinement.
"""

import math
import random
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from .arrays import Array
from .cpu_search import Progress, refine_stack, solve_colors
from .focus import FeatureSpot
from .layers import (
    LUMINANCE,
    LUMINANCE_WEIGHT,
    MAX_SIZE,
    MIN_SIZE,
    MIN_TRANSLUCENT_SIZE,
    OPACITIES,
    Layer,
    SearchConfig,
    as_color,
    background,
    blur_target,
    composite,
    full_error,
    layer_alpha,
    phase_at,
    render_layers,
    score,
)
from .perceptual import DinoDistance
from .polish import gradient_polish, prune, reorder
from .raster import (
    CX,
    CY,
    FLIP,
    OPACITY,
    SHAPE,
    SX,
    SY,
    THETA,
    build_textures,
    crisp_alpha,
    flat_tensor,
    image_tensor,
    soft_alpha,
    to_layer,
)
from .regions import Fit, Region, color_regions, residual_regions
from .shapes import SHAPE_IDS

BATCH = 4096  # candidates rendered at once; larger batches can exhaust GPU memory
STALL_ROUNDS = 12  # stop evolving after this many rounds without progress

# A search only ever adds layers on top, so it cannot put a light base under a dark
# mark (the white of an eye under its pupil). Small winners are therefore also tried
# with a slightly larger copy beneath them.
UNDERLAY_SCALE = 1.35
UNDERLAY_MARGIN = 0.98  # the pair must beat the single layer's error by this factor
UNDERLAY_MARGIN_LIGHT = 0.995  # looser when the lower shape is lighter
MAX_UNDERLAYS = 6


@dataclass
class TorchConfig:
    """Budgets and switches for the torch engine."""

    pool: int = 150_000  # random candidates per feature layer; easier phases use fewer
    survivors: int = 768
    spawn: int = 6  # mutations per survivor per round
    rounds: int = 64
    fitted: int = 2500  # extra candidates around each region that is still wrong
    region_pool: int = 20_000  # random candidates for each region the structure builder paints
    region_fitted: int = 6000
    spot_pool: int = 40_000  # random candidates for each feature spot
    polish_steps: int = 400
    perceptual_weight: float = 0.1
    micro_polish: bool = True
    prune: bool = True
    thorough: bool = False  # no early stop and no smaller budgets for easy phases


class Scorer:
    """Error and best color for a batch of candidate masks over one canvas.

    With mask a over canvas c and target t, the error is quadratic in the color, and
    its coefficients are sums over pixels of a and a^2 times fixed images. Two matrix
    products therefore score a whole batch. The luminance term works the same way.
    """

    def __init__(self, canvas: Tensor, target: Tensor, weight: Tensor) -> None:
        self.k = k = torch.from_numpy(LUMINANCE).to(canvas.device)
        gap = target - canvas
        lum = (canvas * k).sum(1, keepdim=True)
        lum_gap = (target * k).sum(1, keepdim=True) - lum
        w = weight
        self.linear = torch.cat(
            [w * gap, 2 * w * canvas * gap, w * lum_gap, 2 * w * lum * lum_gap], 1
        )
        self.square = torch.cat([w * canvas, w * canvas * canvas, w * lum, w * lum * lum, w], 1)
        self.constant = (w * gap * gap).sum(dim=0)
        self.lum_constant = (w * lum_gap * lum_gap).sum()

    def __call__(self, alphas: Tensor, chunk: int = 2048) -> tuple[Tensor, Tensor]:
        errors, colors = [], []
        for a in torch.split(alphas, chunk):
            one = a @ self.linear
            two = (a * a) @ self.square
            b = one[:, :3] + two[:, :3]
            c = one[:, 3:6] + two[:, 3:6]
            lum_b = one[:, 6:7] + two[:, 6:7]
            lum_c = one[:, 7:8] + two[:, 7:8]
            covered = two[:, 8:9].clamp_min(1e-6)
            color = (b / covered).clamp(0.0, 255.0)
            lum = (color * self.k).sum(1, keepdim=True)
            error = (self.constant + c - 2 * color * b + color * color * covered).sum(dim=1)
            error = (
                error
                + LUMINANCE_WEIGHT
                * (self.lum_constant + lum_c - 2 * lum * lum_b + lum * lum * covered)[:, 0]
            )
            errors.append(error)
            colors.append(color)
        return torch.cat(errors), torch.cat(colors)


class _Sampler:
    """Random candidates, as parameter tensors, from one seeded generator."""

    def __init__(self, device: torch.device, seed: int, shapes: list[str]) -> None:
        self.device = device
        self.allowed = torch.tensor([SHAPE_IDS.index(s) for s in shapes], device=device)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)

    def _uniform(self, *shape: int) -> Tensor:
        return torch.rand(shape, generator=self.generator, device=self.device)

    def _normal(self, n: int, scale: float) -> Tensor:
        return torch.randn(n, generator=self.generator, device=self.device) * scale

    def _integers(self, high: int, n: int) -> Tensor:
        return torch.randint(high, (n,), generator=self.generator, device=self.device)

    def _shapes(self, n: int) -> Tensor:
        return self.allowed[self._integers(len(self.allowed), n)].float()

    def random(self, n: int, t: float, error_map: Tensor, res: int) -> Tensor:
        """Candidates sized for the build phase at `t`, mostly placed where error remains."""
        phase = phase_at(t)
        lo, hi = {"structure": (0.20, 0.85), "feature": (0.02, 0.25), "polish": (0.02, 0.45)}[phase]
        p = torch.empty((n, 8), device=self.device)
        p[:, SHAPE] = self._shapes(n)
        chance = error_map.clamp_min(0) ** 1.5
        chance = chance / chance.sum().clamp_min(1e-9)
        guided = int(n * 0.75)
        picks = torch.multinomial(chance, guided, replacement=True, generator=self.generator)
        jitter = self._uniform(guided, 2)
        p[:guided, CX] = ((picks % res).float() + jitter[:, 0]) / res
        p[:guided, CY] = ((picks // res).float() + jitter[:, 1]) / res
        p[guided:, CX] = self._uniform(n - guided)
        p[guided:, CY] = self._uniform(n - guided)
        log_lo, log_hi = math.log(lo), math.log(hi)
        for column in (SX, SY):
            p[:, column] = torch.exp(log_lo + (log_hi - log_lo) * self._uniform(n))
        p[:, THETA] = self._uniform(n) * 2 * math.pi
        p[:, FLIP] = (self._uniform(n) < 0.5).float()
        p[:, OPACITY] = 1.0
        if phase == "polish":
            choices = torch.tensor([1.0, 1.0, 0.75, 0.5], device=self.device)
            p[:, OPACITY] = choices[self._integers(4, n)]
            _make_small_opaque(p)
        return p

    def around(self, fits: list[Fit], per_fit: int) -> Tensor | None:
        """Candidates jittered around each fitted placement, half of them turned 90 degrees."""
        rows = []
        for fit in fits:
            p = torch.empty((per_fit, 8), device=self.device)
            p[:, SHAPE] = self._shapes(per_fit)
            p[:, CX] = fit.cx + self._normal(per_fit, 0.02)
            p[:, CY] = fit.cy + self._normal(per_fit, 0.02)
            p[:, SX] = (fit.sx * self._normal(per_fit, 0.35).exp()).clamp(0.015, 0.9)
            p[:, SY] = (fit.sy * self._normal(per_fit, 0.35).exp()).clamp(0.015, 0.9)
            quarter = (self._uniform(per_fit) < 0.5).float() * (math.pi / 2)
            p[:, THETA] = fit.theta + quarter + self._normal(per_fit, 0.3)
            p[:, FLIP] = (self._uniform(per_fit) < 0.5).float()
            p[:, OPACITY] = 1.0
            rows.append(p)
        return torch.cat(rows) if rows else None

    def mutate(self, parents: Tensor, spawn: int, translucent: bool) -> Tensor:
        """`spawn` noisy children per parent, grouped by parent."""
        p = parents.repeat_interleave(spawn, dim=0).clone()
        n = p.shape[0]
        roll = self._uniform(n)
        swap = roll < 0.05
        p[swap, SHAPE] = self._shapes(int(swap.sum()))
        flip = (roll >= 0.05) & (roll < 0.11)
        p[flip, FLIP] = 1.0 - p[flip, FLIP]
        move = ~(swap | flip)
        p[:, CX] = torch.where(move, p[:, CX] + self._normal(n, 0.03), p[:, CX])
        p[:, CY] = torch.where(move, p[:, CY] + self._normal(n, 0.03), p[:, CY])
        for column in (SX, SY):
            scaled = p[:, column] * self._normal(n, 0.15).exp()
            p[:, column] = torch.where(move, scaled, p[:, column]).clamp(MIN_SIZE, MAX_SIZE)
        p[:, THETA] = torch.where(move, p[:, THETA] + self._normal(n, 0.2), p[:, THETA])
        if translucent:
            change = roll > 0.9
            choices = torch.tensor(OPACITIES, device=self.device)
            p[change, OPACITY] = choices[self._integers(4, int(change.sum()))]
        _make_small_opaque(p)
        return p


def _make_small_opaque(p: Tensor) -> None:
    p[torch.minimum(p[:, SX], p[:, SY]) < MIN_TRANSLUCENT_SIZE, OPACITY] = 1.0


class _Build:
    """The state of one build: the layers so far and the canvas they make."""

    def __init__(
        self,
        target: Array,
        weight: Array,
        config: SearchConfig,
        budget: TorchConfig,
        device: torch.device,
        perceptual: DinoDistance | None,
        progress: Progress | None,
    ) -> None:
        self.config, self.budget, self.device = config, budget, device
        self.res = config.res
        self.progress = progress
        self.perceptual = perceptual
        self.sampler = _Sampler(device, config.seed, config.shapes)
        self.textures = build_textures(device)
        self.target, self.weight = target, weight
        self.soft = blur_target(target, self.res / 40)
        self.layers = [background(target)]
        self.canvas: Array = np.ones_like(target) * target.mean(axis=(0, 1))
        self.spots_done = False
        self.underlays = 0

    @property
    def full(self) -> bool:
        return len(self.layers) >= self.config.layers

    def report(self) -> None:
        if self.progress:
            self.progress(len(self.layers), self.config.layers, self.canvas)

    def _reference_score(self, layer: Layer, target: Array) -> tuple[float, Array | None]:
        return score(self.canvas, target, layer, self.res, self.weight)

    def _place(self, layer: Layer, color: Array) -> None:
        layer.color = as_color(color)
        self.canvas = composite(self.canvas, layer_alpha(layer, self.res), layer.color)
        self.layers.append(layer)
        self.report()

    def _errors(self, scorer: Scorer, params: Tensor) -> Tensor:
        return torch.cat(
            [scorer(crisp_alpha(p, self.textures, self.res))[0] for p in torch.split(params, BATCH)]
        )

    def _evolve(
        self, scorer: Scorer, params: Tensor, survivors: int, rounds: int, translucent: bool
    ) -> Layer:
        errors = self._errors(scorer, params)
        order = errors.argsort()[:survivors]
        survivors = len(order)
        pool, pool_errors = params[order], errors[order]
        spawn = self.budget.spawn
        best, stalled = float(pool_errors.min()), 0
        for _ in range(rounds):
            children = self.sampler.mutate(pool, spawn, translucent)
            child_errors = self._errors(scorer, children).reshape(survivors, spawn)
            fittest = child_errors.argmin(dim=1)
            fittest_errors = child_errors.gather(1, fittest[:, None])[:, 0]
            better = fittest_errors < pool_errors
            rows = torch.arange(survivors, device=self.device)[better]
            pool[rows] = children.reshape(survivors, spawn, 8)[rows, fittest[better]]
            pool_errors = torch.where(better, fittest_errors, pool_errors)
            current = float(pool_errors.min())
            if current >= best * (1 - 1e-4):
                stalled += 1
                if stalled >= STALL_ROUNDS and not self.budget.thorough:
                    break
            else:
                best, stalled = current, 0
        return to_layer(pool[pool_errors.argmin()].cpu().numpy())

    def _micro_polish(self, layer: Layer, target: Array, steps: int = 25) -> Layer:
        """A few gradient steps on one layer, kept only if the reference score improves."""
        before, color = self._reference_score(layer, target)
        if not self.budget.micro_polish or color is None:
            return layer
        device, res = self.device, self.res
        texture = self.textures[SHAPE_IDS.index(layer.shape)][None]
        canvas, goal = image_tensor(self.canvas, device), image_tensor(target, device)
        pixel_weight = torch.from_numpy(self.weight[..., 0].copy()).to(device).view(1, 1, res, res)
        paint = torch.tensor([c / 255.0 for c in color], device=device).view(1, 3, 1, 1)
        mirror = torch.tensor([-1.0 if layer.flip else 1.0], device=device)
        center = torch.tensor([[layer.cx, layer.cy]], device=device, requires_grad=True)
        log_size = torch.tensor(
            [[math.log(max(layer.sx, 1e-3)), math.log(max(layer.sy, 1e-3))]],
            device=device,
            requires_grad=True,
        )
        theta = torch.tensor([layer.theta], device=device, requires_grad=True)
        optimizer = torch.optim.Adam([center, log_size, theta], lr=2e-3)
        for _ in range(steps):
            alpha = soft_alpha(texture, center, log_size.exp(), theta, mirror, 0.8, res)
            alpha = alpha * layer.opacity
            result = canvas * (1 - alpha) + paint * alpha
            loss = (pixel_weight * (result - goal).pow(2)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            with torch.no_grad():
                center.clamp_(-0.15, 1.15)
                log_size.clamp_(math.log(MIN_SIZE), math.log(MAX_SIZE))
        with torch.no_grad():
            moved = replace(
                layer,
                cx=float(center[0, 0]),
                cy=float(center[0, 1]),
                sx=float(log_size[0, 0].exp()),
                sy=float(log_size[0, 1].exp()),
                theta=float(theta[0]) % (2 * math.pi),
            )
        after, _ = self._reference_score(moved, target)
        return moved if after < before else layer

    def _commit(self, layer: Layer, target: Array) -> bool:
        """Add the layer if it lowers the reference error."""
        error, color = self._reference_score(layer, target)
        if color is None or error >= full_error(self.canvas, target, self.weight) - 1e-3:
            return False
        self._place(layer, color)
        return True

    def _commit_with_underlay(self, layer: Layer, target: Array, t: float) -> bool:
        """Add the layer, with a larger copy beneath it if the pair is clearly better."""
        layer = self._micro_polish(layer, target)
        phase = phase_at(t)
        eligible = phase == "feature" or (phase == "polish" and layer.opacity >= 0.999)
        if (
            not eligible
            or max(layer.sx, layer.sy) > 0.3
            or len(self.layers) + 1 >= self.config.layers
            or self.underlays >= MAX_UNDERLAYS
        ):
            return self._commit(layer, target)
        single, _ = self._reference_score(layer, target)
        under = replace(
            layer,
            sx=min(layer.sx * UNDERLAY_SCALE, MAX_SIZE),
            sy=min(layer.sy * UNDERLAY_SCALE, MAX_SIZE),
            opacity=1.0,
        )
        _, under_color = self._reference_score(under, target)
        if under_color is None:
            return self._commit(layer, target)
        beneath = composite(self.canvas, layer_alpha(under, self.res), under_color)
        pair, color = score(beneath, target, layer, self.res, self.weight)
        if color is None:
            return self._commit(layer, target)
        lighter = float(under_color.sum()) > float(color.sum()) + 60.0
        margin = UNDERLAY_MARGIN_LIGHT if lighter else UNDERLAY_MARGIN
        before = full_error(self.canvas, target, self.weight)
        if pair >= single * margin or pair >= before - 1e-3:
            return self._commit(layer, target)
        self.underlays += 1
        self._place(under, under_color)
        self._place(layer, color)
        return True

    def _local_search(
        self,
        weight: Array,
        t: float,
        pool: int,
        fits: list[Fit],
        per_fit: int,
        survivors: int,
        rounds: int,
        fits_first: bool = False,
    ) -> Layer | None:
        """Search with extra weight on one part of the canvas."""
        weight_t = flat_tensor(weight, self.device)
        canvas_t = flat_tensor(self.canvas, self.device)
        target_t = flat_tensor(self.target, self.device)
        error_map = (weight_t * (canvas_t - target_t) ** 2).sum(dim=1)
        if float(error_map.sum()) <= 0.0:
            return None
        near = self.sampler.around(fits, per_fit) if fits_first else None
        params = self.sampler.random(pool, t, error_map, self.res)
        if not fits_first:
            near = self.sampler.around(fits, per_fit)
        if near is not None:
            params = torch.cat([near, params] if fits_first else [params, near])
        return self._evolve(Scorer(canvas_t, target_t, weight_t), params, survivors, rounds, False)

    def add_regions(self, regions: list[Region]) -> None:
        """Paint the target's large regions, largest first, one layer each.

        Small regions are left out: each costs a layer that features need more.
        """
        budget = self.budget
        for region in [r for r in regions if r.area >= 0.01][:12]:
            if self.full:
                return
            weight = self.weight * (1.0 + 4.0 * region.mask[..., None])
            layer = self._local_search(
                weight,
                0.5,
                budget.region_pool,
                [region.fit],
                budget.region_fitted,
                min(budget.survivors, 384),
                max(budget.rounds // 2, 16),
                fits_first=True,
            )
            if layer is not None:
                self._commit(self._micro_polish(layer, self.target), self.target)

    def add_spots(self, spots: list[FeatureSpot]) -> None:
        """Give each feature spot its own search.

        Candidates otherwise compete on total error, where a small eye always loses to
        a large seam somewhere else.
        """
        res, t = self.res, 0.45
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / res
        for spot in spots:
            if self.full:
                return
            x, y, radius = spot.x / 100.0, spot.y / 100.0, spot.radius / 100.0
            bump = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * radius * radius))
            weight = self.weight * (1.0 + spot.gain * bump.astype(np.float32)[..., None])
            layer = self._local_search(
                weight,
                t,
                self.budget.spot_pool,
                residual_regions(self.canvas, self.target, weight),
                self.budget.fitted,
                min(self.budget.survivors, 512),
                max(self.budget.rounds // 2, 24),
            )
            if layer is not None:
                self._commit_with_underlay(layer, self.target, t)

    def _phase_budget(self, phase: str) -> tuple[int, int, int]:
        """(pool, survivors, rounds): features get all of it, easier phases less."""
        b = self.budget
        if b.thorough or phase == "feature":
            return b.pool, b.survivors, b.rounds
        if phase == "structure":
            return b.pool // 3, min(b.survivors, 768), max(b.rounds // 2, 24)
        return b.pool // 2, b.survivors, max(2 * b.rounds // 3, 32)

    def add_layers(self, spots: list[FeatureSpot]) -> None:
        """Fill the remaining slots, each time where the error is worst."""
        weight_t = flat_tensor(self.weight, self.device)
        while not self.full:
            t = (len(self.layers) - 1) / max(self.config.layers - 1, 1)
            phase = phase_at(t)
            if phase != "structure" and not self.spots_done:
                self.spots_done = True
                self.add_spots(spots)
                continue
            target = self.soft if phase == "structure" else self.target
            target_t = flat_tensor(target, self.device)
            canvas_t = flat_tensor(self.canvas, self.device)
            error_map = (weight_t * (canvas_t - target_t) ** 2).sum(dim=1)
            if self.perceptual is not None:
                # Favor places that are wrong to DINOv2 as well as in color.
                wrong = self.perceptual.patch_residual(
                    image_tensor(self.canvas, self.device), self.res
                )
                error_map = error_map * (1.0 + 2.0 * wrong.reshape(-1))
            if float(error_map.sum()) <= 0.0:
                break
            pool, survivors, rounds = self._phase_budget(phase)
            params = self.sampler.random(pool, t, error_map, self.res)
            near = self.sampler.around(
                residual_regions(self.canvas, target, self.weight), self.budget.fitted
            )
            if near is not None:
                params = torch.cat([params, near])
            scorer = Scorer(canvas_t, target_t, weight_t)
            layer = self._evolve(scorer, params, survivors, rounds, phase == "polish")
            if not self._commit_with_underlay(layer, target, t):
                break

    def polish(self, perceptual_weight: float) -> None:
        context = (self.textures, self.target, self.weight, self.res)
        layers = gradient_polish(
            self.layers,
            *context,
            generator=self.sampler.generator,
            iters=self.budget.polish_steps,
            perceptual=self.perceptual,
            perceptual_weight=perceptual_weight,
        )
        self.layers = solve_colors(reorder(layers, *context), self.target, self.res, self.weight)

    def finish(self) -> None:
        """One refinement sweep with the reference rasterizer, which may also swap shapes."""
        config = replace(self.config, refine_passes=min(self.config.refine_passes, 1))
        rng = random.Random(self.config.seed)
        layers = refine_stack(self.layers, self.target, config, rng, self.weight)
        layers = reorder(layers, self.textures, self.target, self.weight, self.res)
        self.layers = solve_colors(layers, self.target, self.res, self.weight)
        self.canvas = render_layers(self.layers, self.res)
        self.report()


def search(
    target: Array,
    config: SearchConfig,
    budget: TorchConfig | None = None,
    weight: Array | None = None,
    device: str | torch.device = "cpu",
    regions: list[Region] | None = None,
    spots: list[FeatureSpot] | None = None,
    perceptual: DinoDistance | None = None,
    progress: Progress | None = None,
) -> tuple[list[Layer], Array]:
    """Build a stack for `target`, a float array (res, res, 3) in [0, 255].

    `regions` replaces the color regions that the "structure" builder paints first,
    and `spots` are places that each get a search of their own.
    """
    device = torch.device(device)
    budget = budget or TorchConfig()
    if weight is None:
        weight = np.ones((config.res, config.res, 1), dtype=np.float32)
    if budget.perceptual_weight <= 0:
        perceptual = None
    if perceptual is not None:
        goal = image_tensor(target, device)
        perceptual.prepare(goal)
        attention = perceptual.saliency(goal, config.res).cpu().numpy()
        weight = weight * (1.0 + 2.0 * attention[..., None])

    build = _Build(target, weight, config, budget, device, perceptual, progress)
    spots = spots or []
    if config.builder == "structure":
        build.add_regions(regions or color_regions(target))
    build.add_layers(spots)

    # Polish, drop what the polish made redundant, spend the free slots, polish again.
    # The second pass leans harder on the feature distance than on pixels.
    build.polish(budget.perceptual_weight)
    if budget.prune:
        build.layers = prune(build.layers, build.textures, target, weight, config.res)
    build.canvas = render_layers(build.layers, config.res)
    build.report()
    if not build.full:
        build.add_layers(spots)
        build.polish(budget.perceptual_weight * 2)
        build.canvas = render_layers(build.layers, config.res)
        build.report()
    build.finish()
    return build.layers, build.canvas
