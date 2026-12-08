// Direction is motion across a calibrated image corridor, not metric depth.
// No frames, signatures, or identifiable features are retained by this tracker.
export class CrossingCounter {
  constructor() { this.approaches = 0; this.departures = 0; this.reset(); }
  reset() { this.tracks = new Map(); this.signature = ""; this.lastTs = -Infinity; }
  observe(ts, boxes, roi, nearAtTop = false) {
    const sig = [roi, nearAtTop].join(":");
    if (sig !== this.signature || ts <= this.lastTs) this.tracks.clear();
    this.signature = sig; this.lastTs = ts;
    const seen = new Set(), events = [];
    for (const d of boxes) {
      if (!Number.isFinite(d.trackId) || seen.has(d.trackId)) continue;
      const x = (d.x1 + d.x2) / 2, y = d.y2;
      if (x < roi[0] || x > roi[2] || y < roi[1] || y > roi[3]) continue;
      seen.add(d.trackId);
      const rel = (y - roi[1]) / Math.max(1, roi[3] - roi[1]);
      let side = rel <= 0.42 ? -1 : rel >= 0.58 ? 1 : 0;
      if (nearAtTop) side = -side;
      let s = this.tracks.get(d.trackId);
      if (!s || ts - s.last > 0.75) s = {anchor: 0, middle: false, candidate: 0, n: 0};
      this.tracks.set(d.trackId, s); s.last = ts;
      if (side === 0) { s.middle = !!s.anchor; s.candidate = 0; s.n = 0; continue; }
      if (side === s.candidate) s.n++;
      else { s.candidate = side; s.n = 1; }
      if (s.n < 2) continue;
      if (s.anchor && s.anchor !== side && s.middle) {
        const direction = side > 0 ? "approach" : "departure";
        if (side > 0) this.approaches++; else this.departures++;
        events.push({trackId: d.trackId, direction});
      }
      s.anchor = side; s.middle = false;
    }
    // Never infer a crossing through a tracking gap or by stitching two IDs.
    for (const id of this.tracks.keys()) if (!seen.has(id)) this.tracks.delete(id);
    return events;
  }
}

// All pane settings are percentages of the booth ROI; upper side is the
// outside of the receiver unless explicitly reversed. Only coarse luminance
// of the empty pane is retained in RAM. No OCR, snapshots, or person linkage.
export function slotRect(roi, c) {
  const values = [c.slotXPct, c.slotYPct, c.slotWPct, c.slotHPct];
  if (!c.enableDropCounter || !values.every(Number.isFinite)) return null;
  const [x,y,w,h] = values, rw = roi[2]-roi[0], rh = roi[3]-roi[1];
  if (x<0 || y<0 || w<=0 || h<=0 || x+w>100 || y+h>100) return null;
  return [roi[0]+x*rw/100, roi[1]+y*rh/100, w*rw/100, h*rh/100];
}
export class SlotObserver {
  constructor() { this.reset(); }
  reset() { this.base = null; this.warm = 0; this.sig = ""; this.status = "off"; this.t = -Infinity; this.clear(); }
  clear() { this.phase = 0; this.cx = 0; this.y = 0; this.since = 0; this.empty = 0; this.ready = false; }
  update(ts, rgba, w, h, roi, c) {
    const r = slotRect(roi, c);
    if (!r || !rgba || rgba.length !== 4*w*h) { this.reset(); return false; }
    const [x0,y0,rw,rh] = r;
    // Do not interpolate a few privacy pixels into a confident observation.
    const pixelScale = Math.min(1, (c.pixelWidth || 160) / w);
    const cw = Math.min(64, Math.floor(rw*pixelScale)), ch = Math.min(48, Math.floor(rh*pixelScale));
    if (cw < 16 || ch < 12) { this.reset(); this.status="tooSmall"; return false; }
    const sig = [r,w,h,cw,ch,!!c.slotReverse].join(":");
    if (sig !== this.sig || ts<=this.t) { this.reset(); this.sig=sig; }
    if (ts-this.t>0.85) this.clear();
    this.t=ts;
    const a = new Uint8Array(cw*ch), neutral = new Uint8Array(a.length);
    for(let j=0;j<ch;j++) for(let i=0;i<cw;i++) {
      const px = Math.min(w-1,Math.floor(x0+(i+0.5)*rw/cw));
      const py = Math.min(h-1,Math.floor(y0+(j+0.5)*rh/ch));
      const p=4*(py*w+px), k=j*cw+i, R=rgba[p],G=rgba[p+1],B=rgba[p+2];
      a[k]=(R*3+G*6+B)/10; neutral[k]=Math.max(R,G,B)-Math.min(R,G,B)<32;
    }
    if (this.warm < 6) {
      if (!this.base) this.base=new Float32Array(a);
      let noisy=0;
      for(let k=0;k<a.length;k++) if(Math.abs(this.base[k]-a[k])>16) noisy++;
      if(noisy>a.length*.04) { this.base=new Float32Array(a); this.warm=0; }
      for(let k=0;k<a.length;k++) this.base[k]+=(a[k]-this.base[k])/(this.warm+1);
      this.warm++; this.status="calibrating"; return false;
    }
    const m=new Uint8Array(a.length);
    let changed=0, on=0;
    for(let k=0;k<a.length;k++) {
      const delta=a[k]-this.base[k];
      if(Math.abs(delta)>30) changed++;
      if(delta>32 && a[k]>145 && neutral[k]) { m[k]=1;on++; }
    }
    if(changed>a.length*.55) { this.clear();this.status="uncertain";return false; }
    if(!on) {
      this.empty++; this.status="ready";
      let done=false;
      if(this.empty>=2) {
        done=this.phase===3 && ts-this.since<=2.8;
        this.clear(); this.ready=true;
      }
      return done;
    }
    this.empty=0;
    let count=0,target=null;
    const q=new Int32Array(a.length);
    for(let k=0;k<m.length;k++) if(m[k]) {
      let l=0,n=1, x1=cw,y1=ch,x2=0,y2=0; q[0]=k; m[k]=0;
      while(l<n) { const j=q[l++], x=j%cw,y=Math.floor(j/cw);
        x1=Math.min(x1,x);x2=Math.max(x2,x);y1=Math.min(y1,y);y2=Math.max(y2,y);
        for(const z of [x>0?j-1:-1,x+1<cw?j+1:-1,y>0?j-cw:-1,y+1<ch?j+cw:-1]) if(z>=0&&m[z]) {m[z]=0;q[n++]=z;}
      }
      if(n<Math.max(4,a.length*.012)) continue;
      count++;
      const bw=x2-x1+1,bh=y2-y1+1;
      if (n/(bw*bh)<.72 || bw/cw<.16 || bw/cw>.83 || bh/ch<.05 || bh/ch>.50 || (bw*rw/cw)/(bh*rh/ch)<1.15) continue;
      target={x:(x1+x2+1)/(2*cw),y:(y1+y2+1)/(2*ch)};
    }
    if(count!==1 || !target) { this.clear();this.status="uncertain";return false; }
    if(c.slotReverse)target.y=1-target.y;
    if(this.phase && (Math.abs(target.x-this.cx)>.22 || target.y < this.y-.09 || ts-this.since>2.8)){
      this.clear(); this.status="uncertain";return false;
    }
    if(!this.phase && this.ready && target.y<=.39) {this.phase=1;this.since=ts;this.ready=false;}
    else if(this.phase===1 && target.y>.40 && target.y<.64) this.phase=2;
    else if(this.phase===2 && target.y>=.65) this.phase=3;
    this.cx=target.x;this.y=target.y;this.status=this.phase?"candidate":"ready";
    return false;
  }
}
