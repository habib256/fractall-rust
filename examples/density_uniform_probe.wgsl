// Experimental uniform f32 kernel, deliberately excluded from resumable CPU sessions.
@group(0) @binding(0) var<storage, read> points: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> histogram: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> config: array<f32>;
fn next(z:vec2<f32>,c:vec2<f32>)->vec2<f32> {return vec2<f32>(z.x*z.x-z.y*z.y,2.0*z.x*z.y)+c;}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x >= arrayLength(&points) {return;}
    let c=points[id.x]; let cap=u32(config[6]); let family=u32(config[7]);
    var z=vec2<f32>(0.0); var count=0u; var escaped=false;
    for (var i=0u;i<cap;i++) {z=next(z,c);count=i+1u;if dot(z,z)>16.0 {escaped=true;break;}}
    if (family==2u && escaped) || (family!=2u && !escaped) {return;}
    let width=u32(config[4]);let height=u32(config[5]);let size=width*height;
    z=vec2<f32>(0.0);
    for (var i=0u;i<count;i++) {
        z=next(z,c);let p=(z-vec2<f32>(config[0],config[1]))/vec2<f32>(config[2],config[3])+vec2<f32>(0.5);
        if p.x>=0.0 && p.x<1.0 && p.y>=0.0 && p.y<1.0 {
            let index=u32(p.y*f32(height))*width+u32(p.x*f32(width));
            if family==1u {
                if count<=20u {atomicAdd(&histogram[index],1u);}
                if count<=60u {atomicAdd(&histogram[size+index],1u);}
                atomicAdd(&histogram[2u*size+index],1u);
            } else {atomicAdd(&histogram[index],1u);}
        }
    }
}
