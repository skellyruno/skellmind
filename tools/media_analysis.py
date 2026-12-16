"""Bounded audio descriptors, no speech or music interpretation from descriptors alone."""
import numpy as np


def describe(samples, sample_rate):
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
        raise ValueError('sample rate')
    y=np.asarray(samples,dtype=np.float64)
    if y.ndim!=1 or not 1<=len(y)<=30*sample_rate or not np.isfinite(y).all() or np.max(np.abs(y))>8:
        raise ValueError('audio domain')
    rms=float(np.sqrt(np.mean(y*y)));peak=float(np.max(np.abs(y)))
    # 2048-sample windows, 50% overlap, power-weighted spectral centroid.
    width=2048;hop=1024;window=np.hanning(width);freq=np.fft.rfftfreq(width,1/sample_rate)
    frames=[];centroid=[]
    for start in range(0,len(y),hop):
        frame=y[start:start+width];frames.append(float(np.sqrt(np.mean(frame*frame))))
        if len(frame)<width:break
        power=np.abs(np.fft.rfft(frame*window))**2;total=float(power.sum())
        if total>1e-15:centroid.append(float(power@freq/total))
    return {'sample_rate':sample_rate,'duration_seconds':len(y)/sample_rate,'rms':rms,'peak':peak,'crest_factor':peak/rms if rms else None,'mean_frame_spectral_centroid_hz':float(np.mean(centroid)) if centroid else None,'active_frame_fraction':sum(r>=.01 for r in frames)/len(frames),'activity_threshold_rms':.01}
