// Three.js point cloud viewer with point picking (local ENU metres, z up).
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls";
import { GLTFLoader } from "three/GLTFLoader";

const RAMP = [[47, 79, 140], [52, 146, 168], [118, 186, 110], [222, 205, 96], [205, 120, 58], [140, 70, 50]];

function rampColor(t) {
  t = Math.min(Math.max(t, 0), 1) * (RAMP.length - 1);
  const i = Math.min(Math.floor(t), RAMP.length - 2), f = t - i;
  return RAMP[i].map((c, k) => c * (1 - f) + RAMP[i + 1][k] * f);
}

// Scanner colours are sRGB bytes; three.js works in linear light and converts back on output.
const SRGB_TO_LINEAR = new Float32Array(256).map((_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
});
function linearColours(u8, out = new Float32Array(u8.length)) {
  for (let i = 0; i < u8.length; i++) out[i] = SRGB_TO_LINEAR[u8[i]];
  return out;
}

// Points sized in metres (so a close-up stays solid) but never smaller than the slider's pixel size.
function pointMaterial(px, worldSize, tint) {
  return new THREE.ShaderMaterial({
    vertexColors: !tint,
    uniforms: {
      uSize: { value: px }, uWorld: { value: worldSize }, uScale: { value: 500 },
      uTint: { value: new THREE.Color(tint || 0xffffff) },
    },
    vertexShader: `
      uniform float uSize, uWorld, uScale;
      uniform vec3 uTint;
      varying vec3 vColor;
      varying float vPx;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        vPx = clamp(max(uSize, uWorld * uScale / -mv.z), 1.0, 40.0);
        gl_PointSize = vPx;
        #ifdef USE_COLOR
          vColor = color;
        #else
          vColor = uTint;
        #endif
      }`,
    fragmentShader: `
      varying vec3 vColor;
      varying float vPx;
      void main() {
        if (vPx > 3.0 && length(gl_PointCoord - 0.5) > 0.5) discard;
        gl_FragColor = vec4(vColor, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

// Eye-dome lighting (as in CloudCompare / Potree): darkens pixels that have nearer neighbours,
// which outlines edges and gives the point cloud depth without needing normals.
const EDL_SHADER = {
  vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
  fragmentShader: `
    uniform sampler2D tColor, tDepth;
    uniform vec2 uTexel;
    uniform float uNear, uFar, uStrength, uRadius;
    varying vec2 vUv;
    float logDepth(float d) {
      float z = d * 2.0 - 1.0;
      return log2(2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear)));
    }
    void main() {
      vec4 c = texture2D(tColor, vUv);
      float d0 = texture2D(tDepth, vUv).x;
      float shade = 1.0;
      if (d0 < 1.0) {
        float l0 = logDepth(d0), sum = 0.0;
        for (int i = 0; i < 8; i++) {
          float a = float(i) * 0.7853982;
          float dn = texture2D(tDepth, vUv + vec2(cos(a), sin(a)) * uRadius * uTexel).x;
          if (dn < 1.0) sum += max(0.0, l0 - logDepth(dn));
        }
        shade = exp(-sum / 8.0 * 300.0 * uStrength);
      }
      gl_FragColor = vec4(c.rgb * shade, 1.0);
      #include <colorspace_fragment>
    }`,
};

export class CloudViewer {
  constructor(el) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x1b2420);
    this.camera = new THREE.PerspectiveCamera(55, 1, 0.05, 5000);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.addEventListener("change", () => this.render());
    this.clouds = [];
    this.overlay = new THREE.Group();
    this.scene.add(this.overlay);
    this.pointSize = 2;
    this.edl = true;
    this.rt = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthTexture: new THREE.DepthTexture(1, 1) });
    this.edlMat = new THREE.ShaderMaterial({
      ...EDL_SHADER,
      uniforms: { tColor: { value: this.rt.texture }, tDepth: { value: this.rt.depthTexture }, uTexel: { value: new THREE.Vector2() },
        uNear: { value: 0.1 }, uFar: { value: 1000 }, uStrength: { value: 0.55 }, uRadius: { value: 1.5 } },
      depthTest: false, depthWrite: false,
    });
    this.quadScene = new THREE.Scene();
    this.quadScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.edlMat));
    this.quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.extent = 10;
    this.onPick = null;

    let down = null;
    const canvas = this.renderer.domElement;
    canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
    canvas.addEventListener("pointerup", (e) => {
      if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4 && e.button === 0) this.pick(e);
      down = null;
    });
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    const pr = this.renderer.getPixelRatio();
    this.rt.setSize(Math.round(w * pr), Math.round(h * pr));
    this.edlMat.uniforms.uTexel.value.set(1 / (w * pr), 1 / (h * pr));
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.updateScale();
    this.render();
  }

  render() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => {
      this.pending = null;
      const r = this.renderer;
      if (!this.edl) {
        r.setRenderTarget(null);
        r.render(this.scene, this.camera);
        return;
      }
      this.overlay.visible = false;
      r.setRenderTarget(this.rt);
      r.render(this.scene, this.camera);
      this.overlay.visible = true;
      r.setRenderTarget(null);
      this.edlMat.uniforms.uNear.value = this.camera.near;
      this.edlMat.uniforms.uFar.value = this.camera.far;
      r.render(this.quadScene, this.quadCam);
      // measurement markers drawn on top, unshaded
      r.autoClear = false;
      r.render(this.overlay, this.camera);
      r.autoClear = true;
    });
  }

  // pixels per metre at 1 m distance, for world-sized points
  updateScale() {
    const h = this.renderer.domElement.height;
    const scale = h / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2));
    this.clouds.forEach((c) => (c.material.uniforms.uScale.value = scale));
  }

  setEDL(on) {
    this.edl = on;
    this.render();
  }

  // url -> binary file: N*3 float32 xyz followed by N*3 uint8 rgb
  async load(url, { tint = null, matrix = null } = {}) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`could not load point cloud (${res.status})`);
    const buf = await res.arrayBuffer();
    const n = buf.byteLength / 15;
    const pos = new Float32Array(buf, 0, n * 3);
    const rgb = new Uint8Array(buf, n * 12, n * 3);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(linearColours(rgb), 3));
    geom.userData.rgb = rgb.slice();
    // typical point spacing (m) from the footprint, so neighbouring points just touch when zoomed in
    geom.computeBoundingBox();
    const bb = geom.boundingBox, area = Math.max((bb.max.x - bb.min.x) * (bb.max.y - bb.min.y) * 0.6, 1);
    const spacing = Math.min(Math.sqrt(area / Math.max(n, 1)) * 1.25, 0.2);
    const pts = new THREE.Points(geom, pointMaterial(this.pointSize, spacing, tint));
    if (matrix) {
      const m = new THREE.Matrix4();
      m.set(...matrix.flat());
      pts.applyMatrix4(m);
    }
    this.scene.add(pts);
    this.clouds.push(pts);
    if (this.clouds.length === 1) this.fit(pts);
    this.updateScale();
    this.render();
    return { points: n, object: pts };
  }

  // Textured mesh (GLB). Materials are made unlit so the photo texture shows its true colours.
  async loadModel(url, matrix) {
    const gltf = await new GLTFLoader().loadAsync(url);
    const root = gltf.scene;
    root.traverse((o) => {
      if (!o.isMesh) return;
      const old = o.material;
      o.material = new THREE.MeshBasicMaterial({ map: old.map || null, color: old.map ? 0xffffff : (old.color || 0xb0a890),
        vertexColors: !!o.geometry.getAttribute("color") && !old.map, side: THREE.DoubleSide });
      old.dispose();
    });
    const m = new THREE.Matrix4();
    m.set(...matrix.flat());
    const group = new THREE.Group();
    group.add(root);
    group.applyMatrix4(m);
    group.visible = false;
    this.scene.add(group);
    this.model = group;
    return group;
  }

  // "points" or "model"
  showLayer(which) {
    if (this.model) this.model.visible = which === "model";
    this.clouds.forEach((c) => (c.visible = which === "points"));
    this.render();
  }

  fit(obj) {
    obj.geometry.computeBoundingBox();
    const box = obj.geometry.boundingBox.clone().applyMatrix4(obj.matrixWorld);
    const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3());
    this.extent = Math.max(s.x, s.y, 1);
    this.camera.position.set(c.x - this.extent * 0.15, c.y - this.extent * 0.85, c.z + this.extent * 0.6);
    this.controls.target.copy(c);
    this.camera.near = this.extent / 1000;
    this.camera.far = this.extent * 20;
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  setPointSize(px) {
    this.pointSize = px;
    this.clouds.forEach((c) => (c.material.uniforms.uSize.value = px));
    this.render();
  }

  setVisible(i, on) {
    if (this.clouds[i]) this.clouds[i].visible = on;
    this.render();
  }

  // "rgb" (scanner colour) or "elevation"
  colorBy(mode) {
    for (const c of this.clouds) {
      if (!c.material.vertexColors) continue;
      const attr = c.geometry.getAttribute("color");
      if (mode === "rgb") {
        linearColours(c.geometry.userData.rgb, attr.array);
      } else {
        const p = c.geometry.getAttribute("position").array;
        let lo = Infinity, hi = -Infinity;
        for (let i = 2; i < p.length; i += 3) { lo = Math.min(lo, p[i]); hi = Math.max(hi, p[i]); }
        const out = new Uint8Array(attr.array.length);
        for (let i = 0, j = 0; i < p.length; i += 3, j += 3) {
          const col = rampColor((p[i + 2] - lo) / (hi - lo || 1));
          out[j] = col[0]; out[j + 1] = col[1]; out[j + 2] = col[2];
        }
        linearColours(out, attr.array);
      }
      attr.needsUpdate = true;
    }
    this.render();
  }

  pick(event) {
    if (!this.onPick || !this.clouds.length) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const dist = this.camera.position.distanceTo(this.controls.target);
    ray.params.Points.threshold = dist * 0.006;
    if (this.model?.visible) {
      const hit = ray.intersectObject(this.model, true)[0];
      if (hit) this.onPick([hit.point.x, hit.point.y, hit.point.z]);
      return;
    }
    const hits = ray.intersectObjects(this.clouds.filter((c) => c.visible), false);
    if (!hits.length) return;
    // closest to the ray among the nearest few hits, then snap to the actual LiDAR point
    const near = hits.slice(0, 30).sort((a, b) => a.distanceToRay - b.distanceToRay)[0];
    const p = near.object.geometry.getAttribute("position");
    const v = new THREE.Vector3().fromBufferAttribute(p, near.index).applyMatrix4(near.object.matrixWorld);
    this.onPick([v.x, v.y, v.z]);
  }

  // Draw picked points and the connecting polyline (closed for polygons).
  drawShape(points, closed, color = 0xffb347) {
    this.clearShape();
    const r = this.extent * 0.004;
    const sphere = new THREE.SphereGeometry(r, 12, 8);
    const mat = new THREE.MeshBasicMaterial({ color, depthTest: false });
    for (const p of points) {
      const m = new THREE.Mesh(sphere, mat);
      m.position.set(...p);
      m.renderOrder = 10;
      this.overlay.add(m);
    }
    if (points.length > 1) {
      const pts = points.map((p) => new THREE.Vector3(...p));
      if (closed && points.length > 2) pts.push(pts[0]);
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color, depthTest: false }));
      line.renderOrder = 10;
      this.overlay.add(line);
    }
    this.render();
  }

  clearShape() {
    this.overlay.clear();
    this.render();
  }
}

export async function api(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: { "Content-Type": "application/json", "X-CSRFToken": window.CSRF, ...(options.headers || {}) },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `request failed (${res.status})`);
  return data;
}

export const fmt = (v, d = 2) => Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
