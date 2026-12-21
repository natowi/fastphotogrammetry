// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

struct Params { values: array<f32> };
@group(0) @binding(0) var<storage, read> reference: array<f32>;
@group(0) @binding(1) var<storage, read> target_image: array<f32>;
@group(0) @binding(2) var<storage, read_write> costs: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read> p: Params;
@group(0) @binding(5) var<storage, read> depth_planes: array<f32>;
@group(0) @binding(6) var<storage, read> color_images: array<f32>;

fn sample_reference(uv:vec2<f32>, w:u32, h:u32)->f32 {
  let x=clamp(uv.x,0.0,f32(w-1u)); let y=clamp(uv.y,0.0,f32(h-1u));
  let x0=u32(floor(x)); let y0=u32(floor(y)); let x1=min(x0+1u,w-1u); let y1=min(y0+1u,h-1u);
  let fx=x-f32(x0); let fy=y-f32(y0);
  let a=reference[y0*w+x0]; let b=reference[y0*w+x1]; let c=reference[y1*w+x0]; let d=reference[y1*w+x1];
  return mix(mix(a,b,fx),mix(c,d,fx),fy);
}
fn sample_target(uv:vec2<f32>, w:u32, h:u32)->f32 {
  let x=clamp(uv.x,0.0,f32(w-1u)); let y=clamp(uv.y,0.0,f32(h-1u));
  let x0=u32(floor(x)); let y0=u32(floor(y)); let x1=min(x0+1u,w-1u); let y1=min(y0+1u,h-1u);
  let fx=x-f32(x0); let fy=y-f32(y0);
  let a=target_image[y0*w+x0]; let b=target_image[y0*w+x1]; let c=target_image[y1*w+x0]; let d=target_image[y1*w+x1];
  return mix(mix(a,b,fx),mix(c,d,fx),fy);
}
fn sample_color_reference(uv:vec2<f32>, w:u32, h:u32)->vec3<f32>{
  let x=clamp(uv.x,0.0,f32(w-1u)); let y=clamp(uv.y,0.0,f32(h-1u)); let x0=u32(floor(x)); let y0=u32(floor(y)); let x1=min(x0+1u,w-1u); let y1=min(y0+1u,h-1u); let fx=x-f32(x0); let fy=y-f32(y0);
  let a=color_images[(y0*w+x0)*3u]; let b=color_images[(y0*w+x1)*3u]; let c=color_images[(y1*w+x0)*3u]; let d=color_images[(y1*w+x1)*3u];
  let a1=color_images[(y0*w+x0)*3u+1u]; let b1=color_images[(y0*w+x1)*3u+1u]; let c1=color_images[(y1*w+x0)*3u+1u]; let d1=color_images[(y1*w+x1)*3u+1u];
  let a2=color_images[(y0*w+x0)*3u+2u]; let b2=color_images[(y0*w+x1)*3u+2u]; let c2=color_images[(y1*w+x0)*3u+2u]; let d2=color_images[(y1*w+x1)*3u+2u];
  return vec3<f32>(mix(mix(a,b,fx),mix(c,d,fx),fy),mix(mix(a1,b1,fx),mix(c1,d1,fx),fy),mix(mix(a2,b2,fx),mix(c2,d2,fx),fy));
}
fn sample_color_target(uv:vec2<f32>, w:u32, h:u32)->vec3<f32>{
  let x=clamp(uv.x,0.0,f32(w-1u)); let y=clamp(uv.y,0.0,f32(h-1u)); let x0=u32(floor(x)); let y0=u32(floor(y)); let x1=min(x0+1u,w-1u); let y1=min(y0+1u,h-1u); let fx=x-f32(x0); let fy=y-f32(y0); let base=u32(p.values[0])*u32(p.values[1])*3u;
  let a=color_images[base+(y0*w+x0)*3u]; let b=color_images[base+(y0*w+x1)*3u]; let c=color_images[base+(y1*w+x0)*3u]; let d=color_images[base+(y1*w+x1)*3u];
  let a1=color_images[base+(y0*w+x0)*3u+1u]; let b1=color_images[base+(y0*w+x1)*3u+1u]; let c1=color_images[base+(y1*w+x0)*3u+1u]; let d1=color_images[base+(y1*w+x1)*3u+1u];
  let a2=color_images[base+(y0*w+x0)*3u+2u]; let b2=color_images[base+(y0*w+x1)*3u+2u]; let c2=color_images[base+(y1*w+x0)*3u+2u]; let d2=color_images[base+(y1*w+x1)*3u+2u];
  return vec3<f32>(mix(mix(a,b,fx),mix(c,d,fx),fy),mix(mix(a1,b1,fx),mix(c1,d1,fx),fy),mix(mix(a2,b2,fx),mix(c2,d2,fx),fy));
}
fn ref_world(q:vec3<f32>)->vec3<f32>{return vec3<f32>(p.values[16]*q.x+p.values[19]*q.y+p.values[22]*q.z+p.values[25],p.values[17]*q.x+p.values[20]*q.y+p.values[23]*q.z+p.values[26],p.values[18]*q.x+p.values[21]*q.y+p.values[24]*q.z+p.values[27]);}
fn project_target(world:vec3<f32>)->vec2<f32>{let q=world-vec3<f32>(p.values[37],p.values[38],p.values[39]);let z=p.values[34]*q.x+p.values[35]*q.y+p.values[36]*q.z;if(z<=0.000001){return vec2<f32>(-1e5,-1e5);}let xx=p.values[28]*q.x+p.values[29]*q.y+p.values[30]*q.z;let yy=p.values[31]*q.x+p.values[32]*q.y+p.values[33]*q.z;return vec2<f32>(p.values[12]*xx/z+p.values[14],p.values[13]*yy/z+p.values[15]);}
fn project_reference(world:vec3<f32>)->vec2<f32>{let q=world-vec3<f32>(p.values[25],p.values[26],p.values[27]);let z=p.values[22]*q.x+p.values[23]*q.y+p.values[24]*q.z;if(z<=0.000001){return vec2<f32>(-1e5,-1e5);}let xx=p.values[16]*q.x+p.values[17]*q.y+p.values[18]*q.z;let yy=p.values[19]*q.x+p.values[20]*q.y+p.values[21]*q.z;return vec2<f32>(p.values[6]*xx/z+p.values[8],p.values[7]*yy/z+p.values[9]);}
fn ref_ray(x:f32,y:f32)->vec3<f32>{return normalize(ref_world(vec3<f32>((x-p.values[8])/p.values[6],(y-p.values[9])/p.values[7],1.0))-vec3<f32>(p.values[25],p.values[26],p.values[27]));}
fn cross3(a:vec3<f32>,b:vec3<f32>)->vec3<f32>{return cross(a,b);}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x; let w=u32(p.values[0]); let h=u32(p.values[1]); let n=u32(p.values[2]); let r=i32(p.values[3]);
  if(i>=w*h){return;} let x=i%w; let y=i/w;
  // Halo pixels of a microtile only provide image support; their volume
  // entries are never read by the host merge, so do not compute them.
  if(x<u32(p.values[41])||y<u32(p.values[42])||x>=u32(p.values[43])||y>=u32(p.values[44])){return;}
  // AliceVision's texture samplers clamp individual patch samples at the
  // image boundary. Only the patch center needs the actual half-window
  // margin; an additional +2 here became a 24-pixel border after the
  // internal scale/step upsampling.
  let margin=max(r-1,0);
  if(x<u32(margin)||y<u32(margin)||x+u32(margin)>=w||y+u32(margin)>=h){for(var d=0u;d<n;d=d+1u){costs[i*n+d]=255.0;}return;}
  let use_color=p.values[40]>0.5;
  let tw=u32(p.values[10]); let th=u32(p.values[11]);
  var ref_color=vec3<f32>(0.0,0.0,0.0); var center_ref=0.0;
  if(use_color){ref_color=sample_color_reference(vec2<f32>(f32(x),f32(y)),w,h); center_ref=ref_color.x;}else{center_ref=reference[y*w+x];}
  let ref_center=vec3<f32>(p.values[25],p.values[26],p.values[27]);
  let target_center=vec3<f32>(p.values[37],p.values[38],p.values[39]);
  let ray=ref_ray(f32(x),f32(y)); let ray_z=max(dot(ray,vec3<f32>(p.values[22],p.values[23],p.values[24])),1e-6);
  let ray1=ref_ray(f32(x+1u),f32(y));
  let inv_gamma_c=1.0/5.5; let inv_gamma_p=1.0/8.0;
  for(var didx=0u;didx<n;didx=didx+1u){
    let z=depth_planes[didx]; let q=ray*(z/ray_z); let point_z=ref_center+q;
    let uv=project_target(point_z);
    if(uv.x<f32(margin)||uv.y<f32(margin)||uv.x+f32(margin)>=p.values[10]||uv.y+f32(margin)>=p.values[11]){costs[i*n+didx]=255.0;continue;}
    let v1=normalize(ref_center-point_z); let v2=normalize(target_center-point_z);
    let yaxis=cross3(v1,v2); let yn=length(yaxis); if(yn<1e-6){costs[i*n+didx]=255.0;continue;} let ya=yaxis/yn;
    let normal=normalize(v1+v2); let xa_raw=cross3(ya,normal); let xn=length(xa_raw); if(xn<1e-6){costs[i*n+didx]=255.0;continue;} let xa=xa_raw/xn;
    let pd=length(cross(point_z-ref_center,ray1));
    var target_color=vec3<f32>(0.0,0.0,0.0); var target_center_value=0.0;
    if(use_color){target_color=sample_color_target(uv,tw,th); target_center_value=target_color.x;}else{target_center_value=sample_target(uv,tw,th);}
    // Single-pass weighted NCC on centre-shifted samples (the AliceVision
    // simStat accumulator).  Mathematically identical to the former two-pass
    // form while sampling every patch point only once.
    var sw=0.0; var sa=0.0; var sb=0.0; var saa=0.0; var sbb=0.0; var sab=0.0;
    for(var dy=-r;dy<=r;dy=dy+1){for(var dx=-r;dx<=r;dx=dx+1){
      let sample=point_z+xa*(pd*f32(dx))+ya*(pd*f32(dy));
      let rp=project_reference(sample); let tp=project_target(sample);
      var rv=0.0; var tv=0.0; var dc=0.0; var dt=0.0;
      if(use_color){let rc=sample_color_reference(rp,w,h); let tc=sample_color_target(tp,tw,th); rv=rc.x; tv=tc.x; dc=length((rc-ref_color)*255.0); dt=length((tc-target_color)*255.0);}
      else{rv=sample_reference(rp,w,h); tv=sample_target(tp,tw,th);}
      let dist=sqrt(f32(dx*dx+dy*dy));
      let ww=exp(-(dc+dt)*inv_gamma_c-2.0*dist*inv_gamma_p);
      let a=rv-center_ref; let b=tv-target_center_value;
      sw+=ww; sa+=ww*a; sb+=ww*b; saa+=ww*a*a; sbb+=ww*b*b; sab+=ww*a*b;
    }}
    if(sw<=1e-6){costs[i*n+didx]=255.0;continue;}
    let vr=saa-sa*sa/sw; let vt=sbb-sb*sb/sw; let num=sab-sa*sb/sw;
    if(vr<=1e-8||vt<=1e-8){costs[i*n+didx]=255.0;}else{let neg_ncc=-(num/sqrt(vr*vt)); costs[i*n+didx]=min(254.0,max(0.0,(neg_ncc+1.0)*0.5*254.0));}
  }
}
