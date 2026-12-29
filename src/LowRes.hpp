#pragma once

// Low-res render + FXAA/sharpen upscale for Geometry Dash (Geode).
// The level is drawn into a smaller framebuffer (fewer pixels to shade = more FPS),
// then stretched to the real window through a smoothing shader.

namespace lowres {
    // Call first thing in CCDirector::drawScene, before the original call.
    void begin();

    // Called from the CCEGLView::swapBuffers hook (LowResHooks.cpp).
    void present();

    // Called from the CCDirector::setViewport hook (LowResHooks.cpp).
    void fixViewport();
}
