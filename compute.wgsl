// NDHWC tensors, channels packed in groups of four. Weights use K³ × Cin × Cout.
@group(0) @binding(0) var<storage, read> a: array<vec4f>;
@group(0) @binding(1) var<storage, read> b: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(3) var<storage, read> p: array<u32>;

@compute @workgroup_size(128)
fn convolution(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x + p[7];
    if (index >= arrayLength(&dst)) { return; }
    let size = p[0];
    let dim = p[1];
    let ic = p[2];
    let oc = p[3];
    let k = p[4];
    let stride = p[5];
    let offset = p[6];
    let up = p[8] == 1u;
    let channel = index % oc;
    let voxel = index / oc;
    let pos = vec3u(voxel / (dim*dim), (voxel/dim) % dim, voxel % dim);
    var sum = b[offset + channel];
    let base = offset + oc + channel;
    // Transposed convolution gathers only input locations aligned with the stride.
    for (var i = 0u; i < k*k*k; i++) {
        let shift = vec3u(i/(k*k), (i/k)%k, i%k);
        var q = pos * stride + shift - k/2u;
        if (up) {
            let numer = pos + k/2u - shift;
            if (any((numer & vec3u(1u)) != vec3u(0u))) { continue; }
            q = numer / stride;
        }
        if (any(q >= vec3u(size))) { continue; }
        let src = (q.x*size + q.y)*size + q.z;
        let w = base + i*ic*oc;
        if (ic == 1u) {
            sum += a[src/4u][src%4u] * b[w];
        } else {
            for (var c = 0u; c < ic/4u; c++) {
                let v = a[src*(ic/4u) + c];
                let j = w + c*4u*oc;
                sum += v.x*b[j] + v.y*b[j+oc] + v.z*b[j+2u*oc] + v.w*b[j+3u*oc];
            }
        }
    }
    dst[index] = sum;
}

var<workgroup> means: array<vec4f, 128>;
var<workgroup> variances: array<vec4f, 128>;
var<workgroup> counts: array<u32, 128>;

// Merge partial means and centered second moments to avoid cancellation in padded volumes.
@compute @workgroup_size(128)
fn moments(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) group: vec3u) {
    let block = group.x;
    let c = group.y;
    let channels = p[0];
    let idx = block * 128u + tid;
    let limit = p[1];
    var mean = vec4f(0.);
    var m2 = vec4f(0.);
    var n = 0u;
    for (var i = idx; i < limit; i += 128u * p[2]) {
        let v = a[i * channels + c];
        n++;
        let delta = v - mean;
        mean += delta / f32(n);
        m2 += delta * (v - mean);
    }
    means[tid] = mean;
    variances[tid] = m2;
    counts[tid] = n;
    for (var step = 64u; step > 0u; step /= 2u) {
        workgroupBarrier();
        if (tid < step) {
            let j = tid + step;
            let total = counts[tid] + counts[j];
            let ratio = f32(counts[j]) / f32(max(total, 1u));
            let d = means[j] - means[tid];
            variances[tid] += variances[j] + d*d * f32(counts[tid]) * ratio;
            means[tid] += d * ratio;
            counts[tid] = total;
        }
    }
    if (tid == 0u) {
        let out = (block*channels + c)*3u;
        dst[out] = means[0];
        dst[out+1u] = variances[0];
        dst[out+2u] = vec4f(f32(counts[0]));
    }
}

@compute @workgroup_size(64)
fn statistics(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= p[0]) { return; }
    var mean = vec4f(0.);
    var m2 = vec4f(0.);
    var count = 0.;
    for (var i = 0u; i < p[2]; i++) {
        let j = (i*p[0] + id.x)*3u;
        let n = a[j+2u].x;
        let delta = a[j] - mean;
        let ratio = n / (n+count);
        m2 += a[j+1u] + delta*delta*count*ratio;
        mean += delta*ratio;
        count += n;
    }
    dst[id.x*2u] = mean;
    dst[id.x*2u+1u] = inverseSqrt(m2/count + bitcast<f32>(p[3]));
}

@compute @workgroup_size(128)
fn activate(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&dst)) { return; }
    let c = (id.x % p[0])*2u;
    let v = (a[id.x] - b[c])*b[c+1u];
    dst[id.x] = select(v * bitcast<f32>(p[4]), v, v >= vec4f(0.));
}

@compute @workgroup_size(128)
fn combine(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&dst)) { return; }
    if (p[2] == 0u) {
        dst[i] = a[i] + b[i];
    } else {
        let j = i / (p[0]+p[1]);
        let c = i % (p[0]+p[1]);
        if (c < p[0]) { dst[i] = a[j*p[0]+c]; }
        else { dst[i] = b[j*p[1]+c-p[0]]; }
    }
}

@compute @workgroup_size(128)
fn classify(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&dst)) { return; }
    var labels = vec4u(0);
    for (var i = 0u; i < 4u; i++) {
        let j = (id.x*4u+i)*2u;
        var best = a[j].x;
        for (var c = 1u; c < 8u; c++) {
            let logit = a[j+c/4u][c%4u];
            if (logit > best) { best = logit; labels[i] = c; }
        }
    }
    dst[id.x] = vec4f(labels);
}
