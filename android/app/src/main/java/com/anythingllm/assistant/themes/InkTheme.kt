package com.anythingllm.assistant.themes

import android.os.Build
import androidx.annotation.RequiresApi

/**
 * Ink: indigo plumes curling up from the bottom corners in slow tendrils, fanning out and dissolving.
 * Monochrome and moody: deep indigo where the ink is thick, a paler lilac at its thin, curling edges.
 *
 * The plumes are drawn with curl-noise warping: the screen is bent through a divergence-free flow (the
 * curl of a gradient-noise potential) in a few short steps, then sampled as ridges of a noise
 * stretched along the plume's rise. Swirling the sample point this way turns the ridges into curling
 * tendrils that fan out from each corner and thin away up the screen; a slow upward drift and the
 * curl's own slow change with time make the plumes rise. Listening (uEnergy) lengthens the plumes and
 * brightens the ink a little.
 *
 * A heavier shader than the others (gradient noise, several noise calls per pixel), so it renders at a
 * third of the resolution and is scaled up smoothly, as Painterly does - no visible difference for
 * something this soft. It uses gradient noise (`gnoise`) rather than value noise because the contrast
 * of the tendrils would turn value noise's lattice creases into blocks.
 */
@RequiresApi(Build.VERSION_CODES.TIRAMISU)
class InkTheme : ShaderTheme(
    renderScale = 1f / 3f,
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

    // Potential of the flow: gradient noise at a frequency, drifting slowly with time.
    float potential(float2 p, float t) {
        return gnoise(p * 1.15 + float2(t * 0.10, -t * 0.08));
    }

    // One short step through the curl of the potential - the flow swirls (divergence-free) instead of
    // pushing in some direction. Returns the curl (d/dy, -d/dx) of the potential at p.
    float2 curl(float2 p, float t) {
        float e = 0.06;
        float dy = potential(p + float2(0.0, e), t) - potential(p - float2(0.0, e), t);
        float dx = potential(p + float2(e, 0.0), t) - potential(p - float2(e, 0.0), t);
        return float2(dy, -dx) / (2.0 * e);
    }

    // One plume's ink density at the screen point uv (0..1), rising from the corner at x = cx on the
    // bottom edge. In widths, so x runs 0..aspect.
    float plume(float2 uv, float aspect, float t, float cx, float seed, float reach) {
        // Distance up from the bottom edge and inward from the corner, both in screen heights.
        float u = 1.0 - uv.y;
        float dx = uv.x * aspect - cx;

        // Curl-noise warping: two short steps through the flow swirl the sample point, so the ridges
        // sampled below come out as curling tendrils. The upward drift (u * 0.30) means the plumes
        // are sampled further up their length over time, so they appear to rise.
        float2 q = float2(uv.x * aspect + seed, uv.y + seed);
        q += 0.20 * curl(q + float2(0.0, u * 0.30), t);
        q += 0.16 * curl(q * 1.4 + float2(0.0, u * 0.30), t);

        // Sample coordinates relative to the corner; the ridge noise is stretched along the rise, so
        // the tendrils are long in the direction the ink climbs.
        float2 s = float2(q.x - cx - seed, q.y - 1.0);
        float n1 = gnoise(float2(s.x * 4.2 + seed * 1.1 + t * 0.09, s.y * 1.3 - t * 0.16));
        float n2 = gnoise(float2(s.x * 8.5 - seed * 0.7 - t * 0.06, s.y * 2.2 + t * 0.22));

        // Ridges: 1 on the zero lines of the noise, falling away quickly - the strands of ink.
        float ridge = exp(-abs(n1) * 4.0);
        float ridge2 = exp(-abs(n2) * 6.0);
        float body = ridge * 0.9 + ridge2 * 0.40;

        // Where the plume is: its centreline curves inward from the corner as it rises, and the plume's
        // width grows with height (fanning out). It fades with height and dissolves before the top.
        float centre = 0.02 + 0.55 * pow(u, 1.4);
        float width = 0.20 + 0.35 * u;
        float cross = (dx - centre) / width;
        float across = exp(-cross * cross * 1.4);
        float fade = exp(-u / (0.62 * reach)) * (1.0 - smoothstep(0.55, 0.95, u));
        // Nothing below the bottom edge band, so the corner is the source.
        fade *= smoothstep(0.0, 0.03, u);

        return clamp(body * across * fade, 0.0, 1.0);
    }

    half4 main(float2 fragCoord) {
        float2 uv = fragCoord / uRes;
        float aspect = uRes.x / uRes.y;
        float t = uTime;
        // Listening stretches the plumes up the screen.
        float reach = 1.0 + 0.35 * uEnergy;

        // Two plumes, from the bottom-left and bottom-right corners (the right one is mirrored by
        // flipping x, so one function handles both).
        float left = plume(uv, aspect, t, 0.0, 0.0, reach);
        float right = plume(float2(1.0 - uv.x, uv.y), aspect, t + 7.0, 0.0, 37.7, reach);
        float ink = max(left, right);

        // Colour: monochrome indigo - deep where thick, pale lilac at the thin, curling edges.
        float3 deep = float3(0.035, 0.03, 0.13);
        float3 mid = float3(0.15, 0.12, 0.42);
        float3 pale = float3(0.58, 0.56, 0.88);
        float3 col = mix(deep, mid, smoothstep(0.02, 0.30, ink));
        col = mix(col, pale, smoothstep(0.40, 0.92, ink));

        float a = clamp(ink * (0.85 + 0.10 * uEnergy) * uIntensity, 0.0, 0.90);
        return half4(half3(col * a), half(a));
    }
    """.trimIndent()
)
