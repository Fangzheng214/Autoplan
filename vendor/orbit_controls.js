import * as THREE from "three";

/**
 * Low-sensitivity z-up orbit for surgical planning.
 * Left drag rotate, right/middle pan, wheel zoom.
 * Orbit starts only after a few pixels of movement so clicks can hit handles.
 */
export function OrbitControls(camera, domElement) {
  const scope = this;
  this.camera = camera;
  this.domElement = domElement;
  this.enabled = true;
  this.target = new THREE.Vector3();
  this.enableDamping = true;
  this.dampingFactor = 0.22;
  this.rotateSpeed = 0.28;
  this.panSpeed = 0.45;
  this.zoomSpeed = 0.35;
  this.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE,
    MIDDLE: THREE.MOUSE.PAN,
    RIGHT: THREE.MOUSE.PAN,
  };

  const spherical = new THREE.Spherical();
  const sphericalDelta = new THREE.Spherical();
  const panOffset = new THREE.Vector3();
  const offset = new THREE.Vector3();
  const quat = new THREE.Quaternion().setFromUnitVectors(camera.up, new THREE.Vector3(0, 1, 0));
  const quatInv = quat.clone().invert();
  const last = new THREE.Vector2();
  const down = new THREE.Vector2();
  const THRESH = 5;
  let state = 0; // 0 none, 1 rotate, 2 pan
  let armed = 0; // button intent before threshold
  let activeId = null;

  function viewH() {
    return Math.max(domElement.clientHeight || 0, 240);
  }

  function getRadius() {
    return camera.position.distanceTo(scope.target);
  }

  this.update = function () {
    offset.copy(camera.position).sub(scope.target);
    offset.applyQuaternion(quat);
    spherical.setFromVector3(offset);
    spherical.theta += sphericalDelta.theta;
    spherical.phi += sphericalDelta.phi;
    spherical.phi = Math.max(0.08, Math.min(Math.PI - 0.08, spherical.phi));
    spherical.makeSafe();
    offset.setFromSpherical(spherical);
    offset.applyQuaternion(quatInv);
    scope.target.add(panOffset);
    camera.position.copy(scope.target).add(offset);
    camera.lookAt(scope.target);
    if (scope.enableDamping) {
      sphericalDelta.theta *= (1 - scope.dampingFactor);
      sphericalDelta.phi *= (1 - scope.dampingFactor);
      panOffset.multiplyScalar(1 - scope.dampingFactor);
      if (Math.abs(sphericalDelta.theta) < 1e-6) sphericalDelta.theta = 0;
      if (Math.abs(sphericalDelta.phi) < 1e-6) sphericalDelta.phi = 0;
      if (panOffset.lengthSq() < 1e-8) panOffset.set(0, 0, 0);
    } else {
      sphericalDelta.set(0, 0, 0);
      panOffset.set(0, 0, 0);
    }
    camera.updateMatrixWorld();
    return true;
  };

  function onPointerDown(ev) {
    if (!scope.enabled) return;
    if (ev.button === 0) armed = 1;
    else if (ev.button === 1 || ev.button === 2) armed = 2;
    else return;
    state = 0;
    activeId = ev.pointerId;
    last.set(ev.clientX, ev.clientY);
    down.set(ev.clientX, ev.clientY);
  }

  function onPointerMove(ev) {
    if (!scope.enabled || !armed) return;
    if (activeId != null && ev.pointerId !== activeId) return;
    const dx = ev.clientX - last.x;
    const dy = ev.clientY - last.y;
    last.set(ev.clientX, ev.clientY);
    if (!state) {
      const moved = Math.hypot(ev.clientX - down.x, ev.clientY - down.y);
      if (moved < THRESH) return;
      state = armed;
      try { domElement.setPointerCapture(ev.pointerId); } catch (e) {}
    }
    const h = viewH();
    if (state === 1) {
      sphericalDelta.theta -= (2 * Math.PI * dx * scope.rotateSpeed) / h;
      sphericalDelta.phi -= (2 * Math.PI * dy * scope.rotateSpeed) / h;
    } else if (state === 2) {
      const dist = Math.max(getRadius(), 1);
      const x = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
      const y = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1);
      x.multiplyScalar(-dx * dist / h * scope.panSpeed);
      y.multiplyScalar(dy * dist / h * scope.panSpeed);
      panOffset.add(x).add(y);
    }
  }

  function onPointerUp(ev) {
    if (activeId != null && ev.pointerId !== activeId) return;
    armed = 0;
    state = 0;
    activeId = null;
    try { domElement.releasePointerCapture(ev.pointerId); } catch (e) {}
  }

  function onWheel(ev) {
    if (!scope.enabled) return;
    ev.preventDefault();
    let dy = ev.deltaY;
    if (ev.deltaMode === 1) dy *= 16;
    if (ev.deltaMode === 2) dy *= 400;
    dy = Math.max(-48, Math.min(48, dy));
    offset.copy(camera.position).sub(scope.target);
    const radius = Math.max(offset.length(), 1);
    const scale = Math.exp(dy * 0.0012 * scope.zoomSpeed);
    const next = Math.max(8, Math.min(3500, radius * scale));
    offset.multiplyScalar(next / radius);
    camera.position.copy(scope.target).add(offset);
  }

  function onContext(ev) { ev.preventDefault(); }

  domElement.addEventListener("pointerdown", onPointerDown);
  window.addEventListener("pointermove", onPointerMove);
  window.addEventListener("pointerup", onPointerUp);
  window.addEventListener("pointercancel", onPointerUp);
  domElement.addEventListener("wheel", onWheel, { passive: false });
  domElement.addEventListener("contextmenu", onContext);
}
