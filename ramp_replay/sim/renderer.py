"""Offscreen OpenGL renderer for the simulated ramp: sun shadows, textured pavement, sky, sensor noise."""
from __future__ import annotations

import cv2
import moderngl
import numpy as np

_VS = """#version 330
uniform mat4 vp; uniform mat4 light; uniform mat4 model;
in vec3 pos; in vec3 nor; in vec3 col; in float glow;
out vec3 w; out vec3 n; out vec3 c; out vec4 l; out float g;
void main(){ vec4 p=model*vec4(pos,1); w=p.xyz; n=mat3(model)*nor; c=col; g=glow; l=light*p; gl_Position=vp*p; }"""
_FS = """#version 330
uniform sampler2D ground; uniform sampler2DShadow shade; uniform vec3 sun; uniform vec3 eye; uniform vec4 area;
uniform int is_ground; uniform float daylight; uniform float alpha; uniform float haze;
in vec3 w; in vec3 n; in vec3 c; in vec4 l; in float g; out vec4 f;
void main(){
  vec3 base=is_ground==1?texture(ground,(w.xy-area.xy)/area.zw).rgb:c; vec3 N=normalize(n); if(dot(N,eye-w)<0) N=-N;
  float d=max(dot(N,sun),0), s=0; vec3 q=l.xyz/l.w*.5+.5; float b=.0012+.002*(1-d);
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++) s+=texture(shade,vec3(q.xy+vec2(i,j)/3072.,q.z-b)); s/=9;
  vec3 sky=mix(vec3(.33,.32,.30),vec3(.50,.56,.66),N.z*.5+.5);
  vec3 V=normalize(eye-w), H=normalize(V+sun); float sp=is_ground==1?0:pow(max(dot(N,H),0),40)*.35*s;
  vec3 o=base*(sky+vec3(1.0,.95,.86)*d*s*daylight)+sp*daylight; o=mix(o,base*1.6,g);
  f=vec4(pow(mix(o,vec3(.62,.70,.80),1-exp(-length(eye-w)*haze)),vec3(1/2.2)),alpha); }"""
_SVS = "#version 330\nuniform mat4 light; uniform mat4 model; in vec3 pos; void main(){ gl_Position=light*model*vec4(pos,1); }"
_SFS = "#version 330\nvoid main(){}"


def pose(x=0.0, y=0.0, yaw=0.0, z=0.0, scale=1.0):
    c, s = np.cos(yaw) * scale, np.sin(yaw) * scale
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, scale, z], [0, 0, 0, 1]], "f4")


def _ortho(half, near, far):
    return np.array([[1 / half, 0, 0, 0], [0, 1 / half, 0, 0], [0, 0, -2 / (far - near), -(far + near) / (far - near)], [0, 0, 0, 1]])


class Renderer:
    def __init__(self, camera, ground, area, samples=4):
        """ground: BGR texture covering area = (x0, y0, width, depth) in metres, row 0 at the near edge."""
        self.cam, self.area = camera, area
        self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self.shadow = self.ctx.program(vertex_shader=_SVS, fragment_shader=_SFS)
        size = (camera.width, camera.height)
        self.ms = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4, samples=samples)], self.ctx.depth_renderbuffer(size, samples=samples))
        self.out = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4)])
        self.map = self.ctx.depth_texture((3072, 3072))
        self.map.compare_func, self.map.repeat_x, self.map.repeat_y = "<=", False, False
        self.sfbo = self.ctx.framebuffer(depth_attachment=self.map)
        linear = (cv2.cvtColor(ground, cv2.COLOR_BGR2RGB).astype("f4") / 255) ** 2.2
        self.tex = self.ctx.texture((ground.shape[1], ground.shape[0]), 3, linear.tobytes(), dtype="f4")
        self.tex.build_mipmaps()
        self.tex.filter, self.tex.anisotropy = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR), 16.0
        self.meshes = {}
        x0, y0, w, d = area
        quad = np.array([(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0), (x0 + w, y0 + d), (x0, y0 + d)])
        self.add("_ground", np.column_stack([quad, np.zeros(6), np.tile((0, 0, 1, 1, 1, 1, 0), (6, 1))]))
        self._view()

    def add(self, name, mesh):
        vbo = self.ctx.buffer(np.asarray(mesh, "f4").tobytes())
        self.meshes[name] = (self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f 1f", "pos", "nor", "col", "glow")]),
                             self.ctx.vertex_array(self.shadow, [(vbo, "3f 28x", "pos")]))

    def _view(self):
        cam, near, far = self.cam, 0.5, 900.0
        r, f = cam.rotation(), cam.focal
        view = np.eye(4)
        view[:3, :3] = np.stack([r[0], -r[1], -r[2]])
        view[:3, 3] = -view[:3, :3] @ np.array(cam.position, float)
        proj = np.zeros((4, 4))
        proj[0, 0], proj[1, 1] = 2 * f / cam.width, 2 * f / cam.height
        proj[2, 2], proj[2, 3], proj[3, 2] = -(far + near) / (far - near), -2 * far * near / (far - near), -1
        self.vp = proj @ view

    def _light(self, sun, centre, half):
        up = np.array((0, 1.0, 0)) if abs(sun[2]) > .9 else np.array((0, 0, 1.0))
        x = np.cross(up, sun)
        x /= np.linalg.norm(x)
        view = np.eye(4)
        view[:3, :3] = np.stack([x, np.cross(sun, x), sun])
        view[:3, 3] = -view[:3, :3] @ (np.array(centre) + np.array(sun) * 120)
        return _ortho(half, 1, 260) @ view

    def draw(self, items, sun=(-.45, -.35, .82), daylight=1.0, centre=(0, 30, 0), half=42, haze=.0012, noise=2.0, rng=None):
        """items: (mesh name, 4x4 pose[, alpha]). Returns a BGR frame."""
        sun = np.array(sun, float) / np.linalg.norm(sun)
        light = self._light(sun, centre, half)
        ctx, mat = self.ctx, lambda m: np.asarray(m, "f4").T.tobytes()
        ctx.enable(moderngl.DEPTH_TEST)
        self.sfbo.use()
        self.sfbo.clear(depth=1.0)
        self.shadow["light"].write(mat(light))
        for name, model, *rest in items:
            if not rest:
                self.shadow["model"].write(mat(model))
                self.meshes[name][1].render()
        self.ms.use()
        horizon = np.array((.80, .86, .92)) * (.35 + .65 * daylight)
        ctx.clear(*horizon, 1.0)
        self.tex.use(0)
        self.map.use(1)
        p = self.prog
        p["vp"].write(mat(self.vp))
        p["light"].write(mat(light))
        for key, value in dict(ground=0, shade=1, sun=tuple(sun), eye=tuple(self.cam.position), area=tuple(self.area), daylight=daylight, haze=haze, alpha=1.0).items():
            p[key].value = value
        p["is_ground"].value = 1
        p["model"].write(mat(np.eye(4)))
        self.meshes["_ground"][0].render()
        p["is_ground"].value = 0
        ctx.enable(moderngl.BLEND)
        for name, model, *rest in sorted(items, key=len):
            p["alpha"].value = rest[0] if rest else 1.0
            p["model"].write(mat(model))
            self.meshes[name][0].render()
        ctx.disable(moderngl.BLEND)
        ctx.copy_framebuffer(self.out, self.ms)
        img = np.frombuffer(self.out.read(components=3), np.uint8).reshape(self.cam.height, self.cam.width, 3)[::-1, :, ::-1]
        img = cv2.GaussianBlur(img, (0, 0), .7)
        if noise and rng is not None:
            grain = cv2.randn(np.empty(img.shape[:2], np.int16), 0, noise * 16)
            img = np.clip(img.astype(np.int16) + (grain[..., None] >> 4), 0, 255).astype(np.uint8)
        return img
