package com.anythingllm.assistant.themes

import android.os.Build
import androidx.annotation.RequiresApi

/**
 * Caustics: golden sunlight refracted onto a pool floor - a bright, sharp-rimmed web of light crawling
 * slowly over deep blue, shimmering as it goes. Warm palette: deep water blue below, gold to pale
 * cream where the light gathers.
 *
 * The web is a Voronoi lattice of drifting points: every pixel finds its two nearest points (two
 * layers, a coarse network and a finer, fainter one), and the line between two cells is where their
 * distances are equal. `exp(-k * (d2 - d1))` is a bright ridge there and falls away quickly, so the
 * light reads as a web of defined edges over the dark water rather than soft blobs. The points wobble
 * in place with time and the whole lattice is bent by a slow noise warp, so the web crawls; a fast
 * fine noise breaks the lines into glints (the shimmer). The light gathers a little more near the
 * middle, like sun through a window, and the deep water is a slow, uneven wash of blue so its gaps
 * are never flat. Listening (uEnergy) brightens the web slightly.
 *
 * Rendered at half resolution and scaled up: the lines are thicker than a pixel, so the cost halves
 * with no visible difference on a phone screen. The noise contrast is high enough to show value
 * noise's lattice creases, so it uses gradient noise (`gnoise`) as Painterly does.
 */
@RequiresApi(Build.VERSION_CODES.TIRAMISU)
class CausticsTheme : ShaderTheme(
    renderScale = 1f / 2f,
    body = """
    float2 hash2(float2 p) {
        float3 p3 = fract(float3(p.xyx) * float3(0.1031, 0.1030, 0.0973));
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.xx + p3.yz) * p3.zy) * 2.0 - 1.0;
    }

    // Gradient noise, roughly -1..1. The quintic fade keeps it smooth across cell edges - no creases.
    float gnoise(float2 p) {
        float2 i = floor(p);
        float2 f = fract(p);
        float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
        float a = dot(hash2(i), f);
        float b = dot(hash2(i + float2(1.0, 0.0)), f - float2(1.0, 0.0));
        float c = dot(hash2(i + float2(0.0, 1.0)), f - float2(0.0, 1.0));
        float d = dot(hash2(i + float2(1.0, 1.0)), f - float2(1.0, 1.0));
        return 1.4 * mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
    }

    // A point's place in its cell (0..1 each): a stable hash of the cell coordinates plus a slow
    // wobble of its own, so the lattice crawls rather than sliding as a rigid grid.
    float2 cellPoint(float2 cell, float t) {
        float3 p3 = fract(float3(cell.xyx) * float3(0.1031, 0.1030, 0.0973));
        p3 += dot(p3, p3.yzx + 33.33);
        float2 h = fract((p3.xx + p3.yz) * p3.zy);
        float2 h2 = fract((p3.yy + p3.zx) * p3.xz);
        return h + 0.25 * float2(sin(t * 0.9 + h2.x * 6.2831), cos(t * 0.8 + h2.y * 6.2831));
    }

    // Ridge strength of a Voronoi lattice at p: `exp(-k * (d2 - d1))`, where d1 and d2 are the
    // distances to the two nearest points. Zero on a cell border (d1 == d2), falling away quickly;
    // k sets how thin the light line is.
    float voronoiEdge(float2 p, float t, float k) {
        float2 cell = floor(p);
        float2 f = fract(p);
        float d1 = 9.0;
        float d2 = 9.0;
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                float2 o = float2(float(x), float(y));
                float2 q = o + cellPoint(cell + o, t) - f;
                float dd = dot(q, q);
                if (dd < d1) {
                    d2 = d1;
                    d1 = dd;
                } else if (dd < d2) {
                    d2 = dd;
                }
            }
        }
        float gap = sqrt(d2) - sqrt(d1);
        return exp(-gap * k);
    }

    half4 main(float2 fragCoord) {
        float2 uv = fragCoord / uRes;
        float aspect = uRes.x / uRes.y;
        float t = uTime;

        // Screen space in widths both ways, so the cells are round rather than stretched by the
        // portrait screen.
        float2 s = uv * float2(aspect, 1.0);

        // The crawl: a slow noise warp bends the whole lattice (the points' wobble does the rest).
        float2 w = float2(
            gnoise(s * 2.6 + float2(t * 0.06, -t * 0.04)),
            gnoise(s * 2.6 + float2(5.2 - t * 0.03, 1.3 + t * 0.05))
        );

        // Two webs: a coarse one (bright, the main light network) and a finer, fainter one for depth.
        float2 p = s * 6.0 + 0.30 * w;
        float coarse = voronoiEdge(p, t, 13.0);
        float crest = voronoiEdge(p, t, 28.0);

        float2 pf = s * 8.0 + 0.5 * w;
        float fine = voronoiEdge(pf, t * 1.3 + 4.0, 16.0) * 0.55;

        // Shimmer: fast, small noise gating the light so the web breaks into glints and twinkles.
        float glint = 0.70 + 0.30 * gnoise(p * 3.6 + float2(t * 0.9, -t * 0.8));
        float glintFine = 0.70 + 0.30 * gnoise(pf * 4.2 + float2(-t * 0.7, t * 0.6));

        // The network as light 0..1: the ridges plus a hotter core along the sharpest parts.
        float web = clamp((coarse * 0.9 + crest * 0.5) * glint + fine * 1.8 * glintFine, 0.0, 1.0);

        // Sun gathers a little more light near the middle of the screen than at the corners.
        float centre = 1.0 - smoothstep(0.0, 1.0, length((uv - float2(0.5, 0.3)) * 1.35));
        web = clamp(web * 0.92 * (0.8 + 0.3 * centre), 0.0, 1.0);
        // Listening: the web catches a little more light (its glints already move a touch faster).
        web = clamp(web * (1.0 + 0.12 * uEnergy), 0.0, 1.0);

        // Colour: gold on the broad web, pale cream where the light gathers on the crests.
        float3 gold = float3(1.0, 0.80, 0.36);
        float3 cream = float3(1.0, 0.97, 0.84);
        float hot = clamp((web - 0.6) / 0.4, 0.0, 1.0);
        float3 light3 = mix(gold, cream, hot);

        // Deep water: a slow, uneven wash of blue so the dark parts are not flat.
        float3 deep = float3(0.015, 0.12, 0.36);
        float3 mid = float3(0.05, 0.32, 0.62);
        float wash = 0.5 + 0.5 * gnoise(s * 6.0 + float2(-t * 0.03, t * 0.02));
        float3 water = mix(deep, mid, wash);

        // Light painted over the water in the same pass: premultiplied light over a faint blue base.
        float aLight = web * 0.92;
        float aWater = 0.20 + 0.08 * uEnergy;
        float a = aLight + aWater * (1.0 - aLight);
        float3 col = light3 * aLight + water * (aWater * (1.0 - aLight));
        a *= uIntensity;
        return half4(half3(col * uIntensity), half(a));
    }
    """.trimIndent()
)
