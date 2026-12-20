"""Train, quantize and verify a compact imitation controller on CPU.

Usage: python train_policy.py [--epochs 160] [--samples 120000]
Outputs: reproducible model weights, metrics, C99 inference and test vectors.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
from pathlib import Path
import argparse
import json
import time
import warnings
import ctypes
import subprocess
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from policy import teacher_action, ACCEL_LIMITS, FEATURE_SCALES, Int8Policy, FloatPolicy

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'model'


def sample_features(n, rng):
    """Broad synthetic local-state sampling, including a dense near-hover subset."""
    x = rng.uniform(-1, 1, (n, 12))
    # Errors are broad, but velocities and local interaction accelerations tend
    # to be smaller during normal operation. Preserve a broad stress subset.
    j = int(n*.55)
    x[:j, :3] = np.clip(rng.normal(0, .38, (j,3)), -1,1)
    x[:j, 3:6] = np.clip(rng.normal(0, .30, (j,3)), -1,1)
    x[:j, 6:9] = np.clip(rng.normal(0, .25, (j,3)), -1,1)
    x[:j, 9:12] = np.clip(rng.normal(0, .20, (j,3)), -1,1)
    k = int(n*.25)
    x[j:j+k] = rng.normal(0, .055, (k,12))
    # Pure goal error states and disturbance corrections are common in hover.
    k2 = int(n*.10)
    x[j+k:j+k+k2] = 0
    x[j+k:j+k+k2, :3] = rng.uniform(-1,1,(k2,3))
    return x.astype(np.float64)


def quantize(model, calibration):
    x = calibration
    input_scale = 1/127
    scales = [input_scale]
    qw, qb, multipliers, shifts = [], [], [], []
    for i, (w,b) in enumerate(zip(model.coefs_, model.intercepts_)):
        y = x @ w + b
        if i < 2:
            y = np.maximum(0,y)
            output_scale = float(np.max(y)*1.10/127)
        else:
            output_scale = 1/127
        weight_scale = float(np.max(np.abs(w))/127)
        iw = np.clip(np.rint(w/weight_scale),-127,127).astype(np.int8)
        ib = np.rint(b/(input_scale*weight_scale)).astype(np.int32)
        shift = 30
        multiplier = int(round(input_scale*weight_scale/output_scale * (1<<shift)))
        qw.append(iw)
        qb.append(ib)
        multipliers.append(multiplier)
        shifts.append(shift)
        scales.append(output_scale)
        input_scale = output_scale
        x = y
    return qw, qb, np.array(multipliers, np.int32), np.array(shifts, np.int32), scales


def refine_quantization(model, initial_scales):
    """Calibrate activation range and enforce an exact zero-control equilibrium.

    This changes quantized final-layer biases, not the simulation trajectory.
    A separate calibration set selects activation scales; the final test set is
    generated only after these decisions. Quantization remains integer-only.
    """
    calibration=sample_features(4000,np.random.default_rng(3393))
    target=np.clip(model.predict(calibration),-1,1)*ACCEL_LIMITS
    q=Int8Policy.quantize_input(calibration).astype(np.int32)
    wsc=[float(np.max(np.abs(w))/127) for w in model.coefs_]
    qw=[np.clip(np.rint(w/s),-127,127).astype(np.int8)
        for w,s in zip(model.coefs_,wsc)]
    iw=[w.astype(np.int32) for w in qw]
    best=None
    for f1 in np.linspace(.80,1.10,16):
        for f2 in np.linspace(.80,1.10,16):
            scales=[initial_scales[0],initial_scales[1]*f1,
                    initial_scales[2]*f2,initial_scales[3]]
            x=q.copy()
            z=np.zeros((1,12),dtype=np.int32)
            biases=[]
            multipliers=[]
            for i in range(3):
                b=np.rint(model.intercepts_[i]/(scales[i]*wsc[i])).astype(np.int32)
                multiplier=int(round(scales[i]*wsc[i]/scales[i+1]*(1<<30)))
                if i==2:
                    # Zero observations must command exactly zero acceleration.
                    b-=(z@iw[i]+b)[0]
                x=np.clip(((x@iw[i]+b).astype(np.int64)*multiplier+(1<<29))>>30,
                           0 if i<2 else -127,127).astype(np.int32)
                z=np.clip(((z@iw[i]+b).astype(np.int64)*multiplier+(1<<29))>>30,
                           0 if i<2 else -127,127).astype(np.int32)
                biases.append(b)
                multipliers.append(multiplier)
            rmse=float(np.sqrt(np.mean((x/127*ACCEL_LIMITS-target)**2)))
            if best is None or rmse<best[0]:
                best=(rmse,scales,biases,np.array(multipliers,dtype=np.int32),float(f1),float(f2))
    rmse,scales,biases,multipliers,f1,f2=best
    meta={'quantization_calibration_samples':len(calibration),
          'quantization_calibration_seed':3393,
          'activation_scale_search_factors':[f1,f2],
          'quantization_calibration_float_rmse_m_s2':rmse,
          'equilibrium_calibration':'Final INT32 biases adjusted to yield exact zero at zero observations'}
    return qw,biases,multipliers,np.full(3,30,dtype=np.int32),scales,meta


def export_c(qw, qb, muls, shifts):
    header = '''/* Trained INT8 MLP; external preprocessing uses documented physical scales. */
#ifndef TINYSWARM_POLICY_H
#define TINYSWARM_POLICY_H
#include <stdint.h>
#define TINYSWARM_INPUTS 12
#define TINYSWARM_OUTPUTS 3
#define TINYSWARM_PARAMETERS 1571
/* Input: round(clip(normalized_feature,-1,1)*127).
 * Output: signed values /127, multiplied by {4,4,3} m/s^2.
 * Inference buffers: two 32-byte activations plus int64 temporary values.
 * Preprocessing, safety filter and flight stabilization are outside this MLP. */
void tinyswarm_infer(const int8_t input[12], int8_t output[3]);
#endif
'''
    parts = ['#include "tinyswarm_policy.h"\n#include <stddef.h>\n']
    for i,(w,b) in enumerate(zip(qw,qb)):
        parts.append(f'static const int8_t W{i}[{w.shape[0]*w.shape[1]}] = {{'+','.join(str(int(v)) for v in w.ravel())+'};\n')
        parts.append(f'static const int32_t B{i}[{len(b)}] = {{'+','.join(str(int(v)) for v in b)+'};\n')
    parts.append('static const int32_t MULT[3] = {'+','.join(str(int(v)) for v in muls)+'};\n')
    parts.append('static const int32_t SHIFT[3] = {'+','.join(str(int(v)) for v in shifts)+'};\n')
    parts.append('''
static int32_t requantize(int32_t acc, int32_t mul, int32_t shift) {
    int64_t value = (int64_t)acc * mul + ((int64_t)1 << (shift-1));
    int64_t den = (int64_t)1 << shift;
    /* Portable signed floor division, matching the Python arithmetic shift. */
    return (int32_t)(value >= 0 ? value/den : -((-value+den-1)/den));
}
static void layer(const int8_t *x, const int8_t *w, const int32_t *b,
                  int inputs, int outputs, int layer_idx, int relu, int8_t *y) {
    for (int j=0;j<outputs;j++) {
        int32_t acc=b[j];
        for (int k=0;k<inputs;k++) acc += (int32_t)x[k]*w[k*outputs+j];
        int32_t q=requantize(acc,MULT[layer_idx],SHIFT[layer_idx]);
        int32_t lo=relu ? 0 : -127;
        if (q<lo) q=lo;
        if (q>127) q=127;
        y[j]=(int8_t)q;
    }
}
void tinyswarm_infer(const int8_t input[12], int8_t output[3]) {
    int8_t a[32],b[32];
    layer(input,W0,B0,12,32,0,1,a);
    layer(a,W1,B1,32,32,1,1,b);
    layer(b,W2,B2,32,3,2,0,output);
}
''')
    (OUT/'tinyswarm_policy.h').write_text(header)
    (OUT/'tinyswarm_policy.c').write_text(''.join(parts))


def verify_c(policy, vectors, compiler='gcc'):
    libpath=OUT/'libtinyswarm.so'
    cmd=[compiler,'-std=c99','-O3','-fPIC','-shared',str(OUT/'tinyswarm_policy.c'),'-o',str(libpath)]
    subprocess.run(cmd,check=True,capture_output=True)
    lib=ctypes.CDLL(str(libpath))
    ptr=ctypes.POINTER(ctypes.c_int8)
    lib.tinyswarm_infer.argtypes=[ptr,ptr]
    lib.tinyswarm_infer.restype=None
    expected=policy.infer_int8(vectors)
    actual=np.zeros_like(expected)
    for row,out in zip(vectors,actual):
        lib.tinyswarm_infer(row.ctypes.data_as(ptr),out.ctypes.data_as(ptr))
    if not np.array_equal(expected,actual):
        raise AssertionError('C/Python INT8 output mismatch')
    row=np.ascontiguousarray(vectors[0])
    out=np.empty(3,dtype=np.int8)
    xp,yp=row.ctypes.data_as(ptr),out.ctypes.data_as(ptr)
    timings=[]
    for _ in range(5):
        start=time.perf_counter()
        for j in range(10000):
            lib.tinyswarm_infer(xp,yp)
        timings.append((time.perf_counter()-start)/10000*1e6)
    np.savez_compressed(OUT/'c_test_vectors.npz',input=vectors,expected=expected)
    return {'c_python_exact_vectors':len(vectors),'c_python_exact_match':True,
            'host_c_ctypes_median_latency_us':float(np.median(timings)),
            'latency_scope':'CPU host benchmark including Python ctypes call; NOT MCU latency',
            'compiler_command':'gcc -std=c99 -O3 -fPIC -shared tinyswarm_policy.c -o libtinyswarm.so'}


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=160)
    parser.add_argument('--samples',type=int,default=120000)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs'/'trained_model')
    parser.add_argument('--gcc',default='gcc')
    args=parser.parse_args()
    if args.epochs < 1 or args.samples < 100:
        parser.error('Use at least one epoch and 100 training states.')
    OUT=args.output_dir.expanduser().resolve()
    OUT.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(20261220)
    X=sample_features(args.samples,rng)
    Y=teacher_action(X)/ACCEL_LIMITS
    # Validation is generated independently; it is never used as training input.
    Xv=sample_features(20000,np.random.default_rng(8787))
    Yv=teacher_action(Xv)
    model=MLPRegressor(hidden_layer_sizes=(32,32),activation='relu',solver='adam',
          alpha=1e-6,batch_size=512,learning_rate_init=.0015,max_iter=1,
          shuffle=True,random_state=41,tol=0.,n_iter_no_change=args.epochs+1,
          warm_start=True)
    start=time.perf_counter()
    log=[]
    best=float('inf')
    best_weights=None
    for epoch in range(args.epochs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            model.partial_fit(X,Y)
        if epoch%10==0 or epoch==args.epochs-1:
            pred=np.clip(model.predict(Xv),-1,1)*ACCEL_LIMITS
            rmse=float(np.sqrt(np.mean((pred-Yv)**2)))
            record={'epoch':epoch+1,'train_loss':float(model.loss_),
                    'validation_rmse_m_s2':rmse,'elapsed_s':time.perf_counter()-start}
            log.append(record)
            print(json.dumps(record),flush=True)
            if rmse<best:
                best=rmse
                best_weights=([w.copy() for w in model.coefs_],[b.copy() for b in model.intercepts_])
    model.coefs_,model.intercepts_=best_weights
    train_seconds=time.perf_counter()-start
    float_data={f'w{i}':w for i,w in enumerate(model.coefs_)}
    float_data.update({f'b{i}':b for i,b in enumerate(model.intercepts_)})
    np.savez_compressed(OUT/'policy_float.npz',**float_data)
    qw,qb,muls,shifts,scales=quantize(model,np.concatenate((X[:50000],Xv),axis=0))
    qw,qb,muls,shifts,scales,calibration_meta=refine_quantization(model,scales)
    parameter_count=sum(w.size+b.size for w,b in zip(qw,qb))
    payload_bytes=sum(w.nbytes+b.nbytes for w,b in zip(qw,qb))+muls.nbytes+shifts.nbytes
    data={f'w{i}':w for i,w in enumerate(qw)}
    data.update({f'b{i}':b for i,b in enumerate(qb)})
    data.update(multipliers=muls,shifts=shifts,output_scale=np.array(1/127),
                parameter_count=np.array(parameter_count),payload_bytes=np.array(payload_bytes))
    np.savez_compressed(OUT/'policy_int8.npz',**data)
    policy=Int8Policy(OUT/'policy_int8.npz')
    fp=FloatPolicy(OUT/'policy_float.npz')
    pred_float=fp.action(Xv)
    pred_int8=policy.action(Xv)
    errs={
       'float_validation_teacher_rmse_m_s2':float(np.sqrt(np.mean((pred_float-Yv)**2))),
       'int8_validation_teacher_rmse_m_s2':float(np.sqrt(np.mean((pred_int8-Yv)**2))),
       'int8_float_rmse_m_s2':float(np.sqrt(np.mean((pred_int8-pred_float)**2))),
       'int8_validation_teacher_mae_m_s2':float(np.mean(np.abs(pred_int8-Yv))),
       'int8_equilibrium_output_m_s2':policy.action(np.zeros(12)).tolist()}
    # Untouched test distribution: no training, model selection or calibration.
    Xt=sample_features(20000,np.random.default_rng(494941))
    Yt=teacher_action(Xt)
    Ft=fp.action(Xt)
    Qt=policy.action(Xt)
    test_metrics={
       'test_samples':len(Xt),'test_seed':494941,
       'float_test_teacher_rmse_m_s2':float(np.sqrt(np.mean((Ft-Yt)**2))),
       'int8_test_teacher_rmse_m_s2':float(np.sqrt(np.mean((Qt-Yt)**2))),
       'int8_test_float_rmse_m_s2':float(np.sqrt(np.mean((Qt-Ft)**2))),
       'int8_test_teacher_mae_m_s2':float(np.mean(np.abs(Qt-Yt))),
       'test_scope':'Fresh synthetic local states, excluded from training, model selection and calibration; not an unseen physical flight benchmark'}
    export_c(qw,qb,muls,shifts)
    vectors=policy.quantize_input(Xv[:1000])
    verification=verify_c(policy,vectors,args.gcc)
    manifest={
       'project':'TinySwarm','method':'supervised imitation of bounded PD plus local repulsion',
       'trained':True,'training_seed':20261220,'network_seed':41,
       'network':[12,32,32,3],'activations':['relu','relu','linear'],
       'parameters':parameter_count,'multiply_accumulates_per_drone':sum(w.size for w in qw),
       'model_payload_bytes':payload_bytes,
       'model_payload_scope':'int8 weights + int32 biases + int32 requantization multipliers and shifts; excludes code, stack, input preprocessing and output scaling',
       'c_activation_buffer_bytes':64,
       'input_normalization_scales':FEATURE_SCALES.tolist(),
       'input_order':['goal_error_x','goal_error_y','goal_error_z','velocity_x','velocity_y','velocity_z','reference_velocity_x','reference_velocity_y','reference_velocity_z','local_repulsion_x','local_repulsion_y','local_repulsion_z'],
       'output_acceleration_limits_m_s2':ACCEL_LIMITS.tolist(),
       'quantization':'signed INT8 weights and activations; INT32 bias/accumulation; INT64 integer requantization intermediate',
       'activation_scales':scales,'training_samples':len(X),'validation_samples':len(Xv),
       'epochs':args.epochs,'training_seconds':train_seconds,'adam_learning_rate_init':.0015,
       'teacher':{'kp':1.0,'kd':1.6,'expression':'limits*tanh((kp*goal_error+kd*(vref-v)+repulsion)/limits)'},
       **errs,**calibration_meta,**test_metrics,**verification,
       'limitations':['Imitation learning, not multi-agent reinforcement learning',
                      'Local repulsion features are computed by explicit geometry',
                      'Formation targets and safety filtering are external',
                      'No hardware deployment, MCU timing, power or total firmware memory measurements']}
    (OUT/'model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (OUT/'training_log.json').write_text(json.dumps(log,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__': main()
