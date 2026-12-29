#include "LowRes.hpp"

#include <Geode/Geode.hpp>
#include <Geode/modify/CCEGLView.hpp>
#include <Geode/modify/CCDirector.hpp>

using namespace geode::prelude;

// Presents the low-res frame (FXAA + sharpen) right before the buffer swap.
class $modify(LowResView, CCEGLView) {
    void swapBuffers() {
        lowres::present();
        CCEGLView::swapBuffers();
    }
};

// Keeps the small viewport alive when the game resets it mid-frame (scene change, render textures).
class $modify(LowResViewport, CCDirector) {
    void setViewport() {
        CCDirector::setViewport();
        lowres::fixViewport();
    }
};

// ONLY for a standalone mod. Turbo already hooks drawScene: in that case leave this
// undefined and call lowres::begin() inside your existing hook instead.
#ifdef LOWRES_HOOK_DRAWSCENE
class $modify(LowResDraw, CCDirector) {
    void drawScene() {
        lowres::begin();
        CCDirector::drawScene();
    }
};
#endif
