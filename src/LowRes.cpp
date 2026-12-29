#include "LowRes.hpp"

#include <Geode/Geode.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>

using namespace geode::prelude;

namespace {
    // ---- cached settings (updated by listeners, never read per frame from disk) ----
    bool   g_master = true;   // Turbo's existing "enabled" switch
    bool   g_on     = true;   // "lowres"
    double g_scale  = 0.6;    // "lowres-scale"
    double g_aa     = 0.85;   // "lowres-aa"
    double g_sharp  = 0.25;   // "lowres-sharp"

    const char* VERT = R"GLSL(
attribute vec2 a_position;
attribute vec2 a_texCoord;
varying vec2 v_uv;
void main() {
    v_uv = a_texCoord;
    gl_Position = vec4(a_position, 0.0, 1.0);
}
)GLSL";

    // FXAA (Geeks3D / Mitsuhiko-style) on the low-res texture + light unsharp mask.
    const char* FRAG = R"GLSL(
uniform sampler2D u_tex;
uniform vec2  u_texel;   // 1 / lowres size
uniform float u_aa;      // 0..1
uniform float u_sharp;   // 0..1
varying vec2 v_uv;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main() {
    vec3 rgbM  = texture2D(u_tex, v_uv).rgb;
    vec3 col   = rgbM;

    if (u_aa > 0.001) {
        vec3 rgbNW = texture2D(u_tex, v_uv + vec2(-1.0, -1.0) * u_texel).rgb;
        vec3 rgbNE = texture2D(u_tex, v_uv + vec2( 1.0, -1.0) * u_texel).rgb;
        vec3 rgbSW = texture2D(u_tex, v_uv + vec2(-1.0,  1.0) * u_texel).rgb;
        vec3 rgbSE = texture2D(u_tex, v_uv + vec2( 1.0,  1.0) * u_texel).rgb;

        float lumaNW = luma(rgbNW), lumaNE = luma(rgbNE);
        float lumaSW = luma(rgbSW), lumaSE = luma(rgbSE);
        float lumaM  = luma(rgbM);
        float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
        float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

        vec2 dir;
        dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
        dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));

        float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * (1.0 / 8.0)), 1.0 / 128.0);
        float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
        dir = min(vec2(8.0), max(vec2(-8.0), dir * rcpDirMin)) * u_texel;

        vec3 rgbA = 0.5 * (
            texture2D(u_tex, v_uv + dir * (1.0 / 3.0 - 0.5)).rgb +
            texture2D(u_tex, v_uv + dir * (2.0 / 3.0 - 0.5)).rgb);
        vec3 rgbB = rgbA * 0.5 + 0.25 * (
            texture2D(u_tex, v_uv + dir * -0.5).rgb +
            texture2D(u_tex, v_uv + dir *  0.5).rgb);

        float lumaB = luma(rgbB);
        vec3 fx = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
        col = mix(rgbM, fx, u_aa);
    }

    if (u_sharp > 0.001) {
        vec3 n = texture2D(u_tex, v_uv + vec2(0.0,  u_texel.y)).rgb;
        vec3 s = texture2D(u_tex, v_uv + vec2(0.0, -u_texel.y)).rgb;
        vec3 e = texture2D(u_tex, v_uv + vec2( u_texel.x, 0.0)).rgb;
        vec3 w = texture2D(u_tex, v_uv + vec2(-u_texel.x, 0.0)).rgb;
        vec3 blur = (n + s + e + w) * 0.25;
        col = clamp(col + (col - blur) * (u_sharp * 2.0), 0.0, 1.0);
    }

    gl_FragColor = vec4(col, 1.0);
}
)GLSL";

    // x, y, u, v  (triangle strip)
    const GLfloat QUAD[16] = {
        -1.f, -1.f, 0.f, 0.f,
         1.f, -1.f, 1.f, 0.f,
        -1.f,  1.f, 0.f, 1.f,
         1.f,  1.f, 1.f, 1.f,
    };

    struct State {
        GLuint fbo = 0, tex = 0, rbo = 0, prog = 0;
        int    fw = 0, fh = 0;
        GLint  vp[4] = {0, 0, 0, 0};   // the real window viewport
        GLint  prevFbo = 0;
        GLint  uTex = -1, uTexel = -1, uAA = -1, uSharp = -1;
        bool   capturing = false;      // between begin() and present() this frame
        bool   failed = false;         // something broke: stay out of the way for the session
    } S;

    GLuint compile(GLenum type, const char* src) {
        GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char logBuf[1024] = {0};
            glGetShaderInfoLog(s, sizeof(logBuf), nullptr, logBuf);
            log::error("LowRes shader compile failed: {}", logBuf);
            glDeleteShader(s);
            return 0;
        }
        return s;
    }

    bool buildProgram() {
        GLuint v = compile(GL_VERTEX_SHADER, VERT);
        GLuint f = compile(GL_FRAGMENT_SHADER, FRAG);
        if (!v || !f) {
            if (v) glDeleteShader(v);
            if (f) glDeleteShader(f);
            return false;
        }
        GLuint p = glCreateProgram();
        glAttachShader(p, v);
        glAttachShader(p, f);
        // same attribute slots cocos2d uses: 0 = position, 2 = texcoord
        glBindAttribLocation(p, 0, "a_position");
        glBindAttribLocation(p, 2, "a_texCoord");
        glLinkProgram(p);
        glDeleteShader(v);
        glDeleteShader(f);

        GLint ok = 0;
        glGetProgramiv(p, GL_LINK_STATUS, &ok);
        if (!ok) {
            char logBuf[1024] = {0};
            glGetProgramInfoLog(p, sizeof(logBuf), nullptr, logBuf);
            log::error("LowRes program link failed: {}", logBuf);
            glDeleteProgram(p);
            return false;
        }
        S.prog   = p;
        S.uTex   = glGetUniformLocation(p, "u_tex");
        S.uTexel = glGetUniformLocation(p, "u_texel");
        S.uAA    = glGetUniformLocation(p, "u_aa");
        S.uSharp = glGetUniformLocation(p, "u_sharp");
        return true;
    }

    void destroyTarget() {
        if (S.fbo) glDeleteFramebuffers(1, &S.fbo);
        if (S.rbo) glDeleteRenderbuffers(1, &S.rbo);
        if (S.tex) glDeleteTextures(1, &S.tex);
        S.fbo = S.rbo = S.tex = 0;
        S.fw = S.fh = 0;
    }

    bool ensureTarget(int w, int h) {
        if (S.fbo && S.fw == w && S.fh == h) return true;
        destroyTarget();

        GLint oldTex = 0, oldFbo = 0, oldRbo = 0;
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &oldTex);
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &oldFbo);
        glGetIntegerv(GL_RENDERBUFFER_BINDING, &oldRbo);

        glGenTextures(1, &S.tex);
        glBindTexture(GL_TEXTURE_2D, S.tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        // depth+stencil so clipping nodes keep working inside the offscreen target
        glGenRenderbuffers(1, &S.rbo);
        glBindRenderbuffer(GL_RENDERBUFFER, S.rbo);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h);

        glGenFramebuffers(1, &S.fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, S.fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, S.tex, 0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, S.rbo);
        GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);

        glBindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(oldFbo));
        glBindRenderbuffer(GL_RENDERBUFFER, static_cast<GLuint>(oldRbo));
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(oldTex));

        if (status != GL_FRAMEBUFFER_COMPLETE) {
            log::error("LowRes framebuffer incomplete (0x{:X}), disabling for this session", static_cast<unsigned>(status));
            destroyTarget();
            return false;
        }
        S.fw = w;
        S.fh = h;
        return true;
    }

    bool inLevel() {
        return PlayLayer::get() != nullptr;
    }
}

$execute {
    auto* m = Mod::get();
    g_master = m->getSettingValue<bool>("enabled");
    g_on     = m->getSettingValue<bool>("lowres");
    g_scale  = m->getSettingValue<double>("lowres-scale");
    g_aa     = m->getSettingValue<double>("lowres-aa");
    g_sharp  = m->getSettingValue<double>("lowres-sharp");

    listenForSettingChanges<bool>("enabled",       [](bool v)   { g_master = v; });
    listenForSettingChanges<bool>("lowres",        [](bool v)   { g_on = v; });
    listenForSettingChanges<double>("lowres-scale",[](double v) { g_scale = v; });
    listenForSettingChanges<double>("lowres-aa",   [](double v) { g_aa = v; });
    listenForSettingChanges<double>("lowres-sharp",[](double v) { g_sharp = v; });
}

namespace lowres {

void begin() {
    S.capturing = false;
    if (S.failed) return;

    const double scale = std::clamp(g_scale, 0.25, 1.0);
    const bool want = g_master && g_on && scale < 0.99 && inLevel();
    if (!want) {
        if (S.fbo) destroyTarget();   // free VRAM when we're not in a level
        return;
    }

    GLint vp[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, vp);
    if (vp[2] < 64 || vp[3] < 64) return;   // minimized or nonsense

    const int w = std::max(64, static_cast<int>(std::lround(vp[2] * scale)));
    const int h = std::max(64, static_cast<int>(std::lround(vp[3] * scale)));

    if (!S.prog && !buildProgram()) { S.failed = true; return; }
    if (!ensureTarget(w, h))        { S.failed = true; return; }

    std::memcpy(S.vp, vp, sizeof(vp));
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &S.prevFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, S.fbo);
    glViewport(0, 0, S.fw, S.fh);
    S.capturing = true;
}

void present() {
    if (!S.capturing) return;
    S.capturing = false;

    // back to wherever this frame was supposed to end up (normally the window)
    glBindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(S.prevFbo));
    glViewport(S.vp[0], S.vp[1], S.vp[2], S.vp[3]);

    const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    if (scissor) glDisable(GL_SCISSOR_TEST);

    glClear(GL_COLOR_BUFFER_BIT);   // letterbox bars would otherwise keep old pixels

    ccGLUseProgram(S.prog);
    ccGLBindTexture2D(S.tex);
    ccGLBlendFunc(GL_ONE, GL_ZERO);
    glUniform1i(S.uTex, 0);
    glUniform2f(S.uTexel, 1.f / static_cast<float>(S.fw), 1.f / static_cast<float>(S.fh));
    glUniform1f(S.uAA, static_cast<float>(std::clamp(g_aa, 0.0, 1.0)));
    glUniform1f(S.uSharp, static_cast<float>(std::clamp(g_sharp, 0.0, 1.0)));

    ccGLEnableVertexAttribs(kCCVertexAttribFlag_Position | kCCVertexAttribFlag_TexCoords);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), QUAD);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), QUAD + 2);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    ccGLBindTexture2D(0);
    if (scissor) glEnable(GL_SCISSOR_TEST);
}

void fixViewport() {
    // CCDirector::setViewport() just reset the viewport to the full window.
    // While our small framebuffer is bound, push it back to the small size.
    if (!S.capturing) return;
    GLint cur = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &cur);
    if (static_cast<GLuint>(cur) != S.fbo) return;

    GLint vp[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, vp);
    if (vp[2] != S.fw || vp[3] != S.fh) std::memcpy(S.vp, vp, sizeof(vp));  // that was the real one
    glViewport(0, 0, S.fw, S.fh);
}

} // namespace lowres
