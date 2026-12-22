package com.anythingllm.assistant.themes

import android.os.Build
import androidx.annotation.RequiresApi

/**
 * Aurora: vertical curtains of northern light hanging from the top of the screen - teal fading to
 * violet, with bright, defined edges and dark gaps between the ribbons so the screen stays readable.
 * The ribbons ripple down their height and drift sideways at different speeds, like sheets of light
 * crossing one another. Listening stretches them longer and brightens them.
 *
 * A single full-screen shader: every pixel sits in one of a row of columns across the screen. In a
 * column, the ribbon is a band across its width - a bright core falling off to the column's dark
 * borders (the gaps), bent by a slow ripple down its height - while a slow noise across the screen
 * decides how far each curtain hangs before it fades into the dark. Motion is computed from screen
 * space, so the bends travel smoothly across the columns.
 *
 * Built on gradient noise (`gnoise`) rather than the prelude's value noise: this look has the contrast
 * to show value noise's creases along its square lattice, as Painterly notes.
 */
@RequiresApi(Build.VERSION_CODES.TIRAMISU)
class AuroraTheme : ShaderTheme(
    // The ribbons' thin bright edges are what the eye notices first: draw at full resolution.
    renderScale = 1f,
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

    half4 main(float2 fragCoord) {
        float2 uv = fragCoord / uRes;
        float aspect = uRes.x / uRes.y;
        float t = uTime;

        // Column space: x across in curtain widths (7 curtains across the screen); y down in curtain
        // widths, 0 at the top of the screen.
        float sx = uv.x * 7.0;
        float sy = uv.y * aspect * 7.0;
        float col = floor(sx);
        float fx = fract(sx);                       // 0..1 across the column, 0 at its left border
        float id = hash(float2(col, 7.3));

        // How far the curtain hangs, as a fraction of the screen height: noise on the column's own
        // fixed row, so it only changes with x and time - a slow swell sweeping between ribbons.
        // Listening stretches them longer.
        float reach = 0.62 + 0.40 * noise(float2(sx * 0.35 + t * 0.06, id * 17.0 + 1.0));
        reach *= 1.0 + 0.35 * uEnergy;

        // Height down the curtain in its own lengths: bright at the top, thinning as it goes, gone in a
        // soft fade at its length.
        float depth = uv.y / reach;
        float fall = exp(-depth * 1.4) * (1.0 - smoothstep(0.72, 1.0, depth));

        // Ripple: the ribbon bends sideways as it falls. Noise smooth in x and y, so neighbouring
        // columns bend together, and the bends travel slowly downwards. In curtain widths.
        float ripple = 0.16 * gnoise(float2(sx * 0.55 + t * 0.12, sy * 0.9 - t * 0.5))
                     + 0.07 * gnoise(float2(sx * 1.1 - t * 0.25, sy * 2.1 + t * 0.85 + 5.0));

        // Where the ribbon's core sits across its column this frame: each has its own slow sway, so
        // ribbons drift past one another instead of moving as one sheet. In curtain widths.
        float sway = 0.10 * sin(t * 0.17 + id * 6.2831) + 0.04 * sin(t * 0.33 + id * 13.7);

        // Across the column: 1 at the core, 0 at the column border (the dark gap). The band's half
        // width keeps the core well clear of the border.
        float bandHalf = 0.40 + 0.08 * hash(float2(col, 3.1));
        float d = abs(fx - bandHalf - sway - ripple);
        float band = 1.0 - smoothstep(0.04, bandHalf, d);

        // Defined edge: a bright core with a quick falloff, and its brightest line as a rim of light.
        float core = band * band;
        float rim = smoothstep(0.45, 0.80, band) * (1.0 - smoothstep(0.80, 1.0, band));

        // Along the height the brightness varies like the folds of a real aurora: soft bands of light
        // sliding down the ribbon.
        float along = 0.60 + 0.40 * gnoise(float2(sx * 0.5, sy * 2.4 - t * 0.55));
        // Each curtain has its own strength.
        float lit = 0.65 + 0.35 * hash(float2(col, 21.7));

        float light = (core * 0.8 + rim * 0.6) * along * lit * fall;

        // Colour: teal where the curtain is dense at the top, shifting to violet as it thins out and
        // hangs lower; the bright rim tinted a pale mint. Mostly by height, with some variation per
        // column so neighbouring curtains differ.
        float3 teal = float3(0.03, 0.72, 0.60);
        float3 violet = float3(0.47, 0.26, 0.90);
        float3 mint = float3(0.62, 0.98, 0.86);
        float shift = clamp(depth * 1.15 + 0.18 * (id - 0.5), 0.0, 1.0);
        float3 col3 = mix(teal, violet, shift);
        col3 = mix(col3, mint, rim * 0.6);

        // Brighter and longer while listening; times the frame intensity so it fades with the overlay.
        float a = clamp(light * (1.0 + 0.15 * uEnergy) * uIntensity, 0.0, 0.95);
        return half4(half3(col3 * a), half(a));
    }
    """.trimIndent()
)
