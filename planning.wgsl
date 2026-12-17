@group(0) @binding(0) var<storage, read> volume: array<u32>;
@group(0) @binding(1) var<storage, read> config: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
@group(0) @binding(3) var<storage, read> coordinates: array<vec4f>;

@compute @workgroup_size(64)
fn foreground(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&result)) { return; }
    var mask = 0u;
    for (var j = 0u; j < 16u; j++) {
        let index = id.x * 16u + j;
        if (index >= config[0]) { break; }
        let label = (volume[index / 2u] >> ((index % 2u) * 16u)) & 65535u;
        if (label > 0u && label < 32768u) { mask |= 1u << j; }
    }
    result[id.x] = mask;
}

fn bone_value(p: vec3u, dims: vec3u) -> f32 {
    let index = (p.x * dims.y + p.y) * dims.z + p.z;
    return f32((volume[index / 32u] >> (index % 32u)) & 1u);
}

@compute @workgroup_size(64)
fn sample_bone(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&result)) { return; }
    let p = coordinates[id.x].xyz;
    let dims = vec3u(config[0], config[1], config[2]);
    let high = vec3f(dims - 1u);
    let eps = bitcast<f32>(config[3]);
    // Recheck edge coordinates and threshold ties with the original float64 calculation.
    if (any(p < vec3f(-eps)) || any(p > high + eps)) {
        result[id.x] = 0u;
        return;
    }
    if (any(p < vec3f(eps)) || any(p > high - eps)) {
        result[id.x] = 2u;
        return;
    }
    let a = vec3u(floor(p));
    let b = a + 1u;
    let f = fract(p);
    let x00 = mix(bone_value(a, dims), bone_value(vec3u(b.x, a.yz), dims), f.x);
    let x10 = mix(bone_value(vec3u(a.x, b.y, a.z), dims), bone_value(vec3u(b.xy, a.z), dims), f.x);
    let x01 = mix(bone_value(vec3u(a.xy, b.z), dims), bone_value(vec3u(b.x, a.y, b.z), dims), f.x);
    let x11 = mix(bone_value(vec3u(a.x, b.yz), dims), bone_value(b, dims), f.x);
    let occupancy = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
    result[id.x] = select(u32(occupancy >= 0.5), 2u, abs(occupancy - 0.5) <= eps);
}

@compute @workgroup_size(64)
fn cylinder(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&result)) { return; }
    let d = vec3f(bitcast<f32>(config[0]), bitcast<f32>(config[1]), bitcast<f32>(config[2]));
    let axial = dot(coordinates[id.x].xyz, d);
    let radial = coordinates[id.x].xyz - axial * d;
    let radial_sq = select(dot(radial, radial), dot(coordinates[id.x].xyz, coordinates[id.x].xyz) - axial * axial, config[7] == 1u);
    let end = bitcast<f32>(config[3]);
    let radius_sq = bitcast<f32>(config[4]);
    let axial_eps = bitcast<f32>(config[5]);
    let radial_eps = bitcast<f32>(config[6]);
    let inside = axial >= 0.0 && axial <= end && radial_sq <= radius_sq;
    let tied = abs(axial) <= axial_eps || abs(axial - end) <= axial_eps || abs(radial_sq - radius_sq) <= radial_eps;
    result[id.x] = select(u32(inside), 2u, tied);
}

@compute @workgroup_size(64)
fn halfspaces(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&result)) { return; }
    var tied = false;
    for (var i = 0u; i < config[0]; i++) {
        let k = 2u + 4u * i;
        let n = vec3f(bitcast<f32>(config[k]), bitcast<f32>(config[k + 1u]), bitcast<f32>(config[k + 2u]));
        let distance = dot(coordinates[id.x].xyz, n) + bitcast<f32>(config[k + 3u]);
        let eps = bitcast<f32>(config[1]);
        if (distance < -eps) {
            result[id.x] = 0u;
            return;
        }
        tied = tied || distance <= eps;
    }
    result[id.x] = select(1u, 2u, tied);
}
