// The overlay's slow-changing passes kept in textures between frames (T-1638, notes/T-1618.md): the
// track and line strokes are millions of instances, and while the clock runs only the trains move.
// Each layer is drawn into an offscreen target with the overlay canvas's own multisampling and
// stencil, resolved into a texture, and copied onto the canvas each frame with the same
// premultiplied blend the strokes use, so the picture is the one drawn directly.
//
// T-7650: the picture is used only if the graphics card made its buffers whole (`fits`), first with
// the canvas's antialiasing, then without. A card short of memory can refuse them without any
// exception, and what is drawn into them is then lost: with no picture the caller draws straight
// onto the canvas.

import { compile, takeErrors } from "./gl";

const VS = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}`;
const FS = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
out vec4 o;
void main() {
  o = texelFetch(u_tex, ivec2(gl_FragCoord.xy), 0);
}`;
/** a texture unit none of the renderer's passes use */
const UNIT = 12;
/** rows read back at a time (`coloured`), so a large window's picture is never held whole */
const STRIP = 64;

export class StrokeCache {
  private prog: WebGLProgram;
  private uTex: WebGLUniformLocation | null;
  /** the canvas's antialiasing, which the buffers are tried with first */
  private canvasSamples: number;
  /** what the buffers were made with */
  private samples = 0;
  /** where layers are drawn: multisampled renderbuffers, or (without MSAA) each layer's texture */
  private drawFb: WebGLFramebuffer[] = [];
  private resolveFb: WebGLFramebuffer[] = [];
  private tex: WebGLTexture[] = [];
  private rbs: WebGLRenderbuffer[] = [];
  private w = 0;
  private h = 0;
  /** the size `fits` last tried and its answer, kept apart from the size made so that a size the card refused is not
   * tried again every frame */
  private asked: { w: number; h: number; ok: boolean } | null = null;
  /** what the textures were drawn with; NaN-free numbers compared one by one */
  private key: number[] = [];
  private keyObj: unknown = null;
  /** times the layers were drawn (checks read it) */
  redraws = 0;

  constructor(private gl: WebGL2RenderingContext, private layers: number) {
    this.prog = compile(gl, VS, FS);
    this.uTex = gl.getUniformLocation(this.prog, "u_tex");
    this.canvasSamples = Math.min(gl.getParameter(gl.SAMPLES) ?? 0, gl.getParameter(gl.MAX_SAMPLES) ?? 0);
  }

  /** There is a picture to use at this size, its buffers made here when the size is new. */
  fits(w: number, h: number): boolean {
    if (w <= 0 || h <= 0) return false;
    if (this.asked?.w !== w || this.asked.h !== h) {
      const n = this.canvasSamples;
      this.asked = { w, h, ok: this.allocate(w, h, n) || (n > 1 && this.allocate(w, h, 0)) };
    }
    return this.asked.ok;
  }

  /** The layers need drawing again: drawn with another `key` (numbers) or `obj` (by identity), or
   * not since their buffers were made. Takes the new key. */
  stale(key: number[], obj: unknown): boolean {
    const k = this.key;
    let same = obj === this.keyObj && k.length === key.length;
    for (let i = 0; same && i < key.length; i++) same = k[i] === key[i];
    if (same) return false;
    this.key = key;
    this.keyObj = obj;
    return true;
  }

  /** Forget what was drawn: the next `stale` is true. */
  clear() {
    this.key = [];
  }

  /** Make the buffers: false, and none kept, unless every framebuffer is complete and WebGL has no error. */
  private allocate(w: number, h: number, samples: number): boolean {
    const gl = this.gl;
    this.drop();
    takeErrors(gl);
    this.w = w;
    this.h = h;
    this.samples = samples;
    const rb = (format: number) => {
      const r = gl.createRenderbuffer()!;
      gl.bindRenderbuffer(gl.RENDERBUFFER, r);
      if (samples > 1) gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, format, w, h);
      else gl.renderbufferStorage(gl.RENDERBUFFER, format, w, h);
      this.rbs.push(r);
      return r;
    };
    const depth = rb(gl.DEPTH24_STENCIL8);
    gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    for (let i = 0; i < this.layers; i++) {
      if (samples > 1) {
        const fb = gl.createFramebuffer()!;
        gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, rb(gl.RGBA8));
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, depth);
        this.drawFb.push(fb);
      }
      const t = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      this.tex.push(t);
      const fb = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      if (samples <= 1) {
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, depth);
        this.drawFb.push(fb);
      }
      this.resolveFb.push(fb);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    const whole = [...this.targets()].every((f) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const ok = !takeErrors(gl) && whole;
    if (!ok) this.drop();
    return ok;
  }

  private targets() {
    return new Set([...this.drawFb, ...this.resolveFb]);
  }

  /** Give the buffers back: the next `fits` makes them again. */
  free() {
    this.drop();
    this.asked = null;
  }

  private drop() {
    const gl = this.gl;
    this.clear();
    for (const f of this.targets()) gl.deleteFramebuffer(f);
    for (const t of this.tex) gl.deleteTexture(t);
    for (const r of this.rbs) gl.deleteRenderbuffer(r);
    this.drawFb = [];
    this.resolveFb = [];
    this.tex = [];
    this.rbs = [];
    this.w = this.h = 0;
  }

  /** Draw layer `i` from here until `end`: its target bound and cleared, the viewport its size. */
  begin(i: number) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.drawFb[i]);
    gl.viewport(0, 0, this.w, this.h);
    gl.clearColor(0, 0, 0, 0);
    gl.clearStencil(0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    this.redraws += i === 0 ? 1 : 0;
  }

  /** Layer `i` is drawn: resolved into its texture, and the canvas bound again with `vp` as viewport. */
  end(i: number, vp: readonly [number, number]) {
    const gl = this.gl;
    if (this.samples > 1) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.drawFb[i]);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.resolveFb[i]);
      gl.blitFramebuffer(0, 0, this.w, this.h, 0, 0, this.w, this.h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, vp[0], vp[1]);
  }

  /** Layer `i` over what is drawn, as the strokes blend (premultiplied); stencil and blend as set. */
  draw(i: number) {
    const gl = this.gl;
    gl.useProgram(this.prog);
    gl.activeTexture(gl.TEXTURE0 + UNIT);
    gl.bindTexture(gl.TEXTURE_2D, this.tex[i]);
    gl.uniform1i(this.uTex, UNIT);
    gl.bindVertexArray(null);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE0);
  }

  /** T-7665: for a feedback report, the antialiasing the picture was made with; null without one of this size */
  madeWith(w: number, h: number): number | null {
    return this.resolveFb.length && w === this.w && h === this.h ? this.samples : null;
  }

  /** T-7665: for a feedback report, how many of the picture's pixels hold anything, read back from the graphics card.
   * Never used to decide: some privacy browsers alter or refuse such a read. The errors before it are taken first, so one
   * after it is the read's own. */
  coloured(): string {
    const { gl, w, h } = this, px = new Uint8Array(w * STRIP * 4);
    takeErrors(gl);
    let coloured = 0;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.resolveFb[0]);
    for (let y = 0; y < h; y += STRIP) {
      const rows = Math.min(STRIP, h - y);
      gl.readPixels(0, y, w, rows, gl.RGBA, gl.UNSIGNED_BYTE, px);
      for (let i = 3; i < w * rows * 4; i += 4) if (px[i]) coloured++;
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    return takeErrors(gl) ? "not read" : `${coloured}`; // i18n-ignore: sent in a report
  }
}
