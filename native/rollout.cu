// Persistent binary worker: one CUDA thread evaluates one candidate trajectory.
// CPU and GPU share the float32 objective; no fast-math approximation is enabled.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
__host__ __device__ float clip(float x, float lo, float hi) {
  return fminf(hi, fmaxf(lo, x));
}
__host__ __device__ float score(int n, int horizon, int count,
                               const float* params, const float* obstacles,
                               const float* actions) {
  float x=params[0], y=params[1], cost=0;
  for (int t=0; t<horizon; ++t) {
    const int offset=(n*horizon+t)*2;
    const float ax=actions[offset], ay=actions[offset+1];
    float nx=clip(x+0.075f*ax,0.022f,0.978f);
    float ny=clip(y+0.075f*ay,0.022f,0.978f);
    const float dx=nx-x, dy=ny-y;
    bool hit=false;
    for (int j=0; j<count; ++j) {
      const float* o=obstacles+3*j;
      const float u=clip(((o[0]-x)*dx+(o[1]-y)*dy)/(dx*dx+dy*dy+1e-12f),0,1);
      const float ex=x+u*dx-o[0], ey=y+u*dy-o[1], r=o[2]+0.022f;
      if (ex*ex+ey*ey<r*r) {hit=true; break;}
    }
    if (hit) {cost+=3; nx=x; ny=y;}
    x=nx; y=ny;
    const float gx=x-params[2], gy=y-params[3];
    cost+=0.3f*(gx*gx+gy*gy)+0.003f*(ax*ax+ay*ay);
  }
  const float gx=x-params[2], gy=y-params[3];
  return cost+12*(gx*gx+gy*gy);
}
__global__ void rollout(int population, int horizon, int count,
                        const float* params, const float* obstacles,
                        const float* actions, float* costs) {
  const int n=blockIdx.x*blockDim.x+threadIdx.x;
  if (n<population) costs[n]=score(n,horizon,count,params,obstacles,actions);
}
void readExact(void* target, size_t bytes) {
  if (fread(target,1,bytes,stdin)!=bytes) throw std::runtime_error("Truncated request");
}
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
struct DeviceBuffers {
  float *input=nullptr, *output=nullptr;
  size_t inputCapacity=0, outputCapacity=0;
  cudaEvent_t begin=nullptr, end=nullptr;
  void reserve(size_t inputs, size_t outputs) {
    if (!begin) {check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));}
    if (inputs>inputCapacity) {
      check(cudaFree(input)); input=nullptr;
      check(cudaMalloc(&input,inputs)); inputCapacity=inputs;
    }
    if (outputs>outputCapacity) {
      check(cudaFree(output)); output=nullptr;
      check(cudaMalloc(&output,outputs)); outputCapacity=outputs;
    }
  }
  ~DeviceBuffers() {
    if(input) cudaFree(input);
    if(output) cudaFree(output);
    if(begin) cudaEventDestroy(begin);
    if(end) cudaEventDestroy(end);
  }
};
int main(int argc, char** argv) {
  try {
    if (argc!=2 || (strcmp(argv[1],"cpu") && strcmp(argv[1],"cuda")))
      throw std::runtime_error("Usage: rollout-worker cpu|cuda");
    const bool gpu=!strcmp(argv[1],"cuda");
    if (gpu) check(cudaSetDevice(0)); // Select physical GPU with CUDA_VISIBLE_DEVICES.
    DeviceBuffers device;
    while (true) {
      uint32_t header[3];
      const size_t received=fread(header,1,sizeof(header),stdin);
      if (!received && feof(stdin)) break;
      if (received!=sizeof(header)) throw std::runtime_error("Truncated header");
      const uint32_t n=header[0], h=header[1], k=header[2];
      const size_t actionCount=size_t(n)*h*2;
      if (!n || !h || k>16 || actionCount>64*1024*1024)
        throw std::runtime_error("Invalid dimensions (max 256 MiB actions, 16 obstacles)");
      std::vector<float> input(4+k*3+actionCount), costs(n);
      readExact(input.data(),input.size()*sizeof(float));
      const size_t inputBytes=input.size()*sizeof(float), outputBytes=n*sizeof(float);
      double computeMs, serviceMs;
      if (gpu) {
        device.reserve(inputBytes,outputBytes); // Capacity growth excluded from service timer.
        const auto start=Clock::now();
        check(cudaMemcpy(device.input,input.data(),inputBytes,cudaMemcpyHostToDevice));
        check(cudaEventRecord(device.begin));
        rollout<<<(n+127)/128,128>>>(n,h,k,device.input,device.input+4,
                                    device.input+4+k*3,device.output);
        check(cudaGetLastError());
        check(cudaEventRecord(device.end));
        check(cudaMemcpy(costs.data(),device.output,outputBytes,cudaMemcpyDeviceToHost));
        serviceMs=elapsed(start); // Blocking D2H includes kernel completion.
        float ms; check(cudaEventElapsedTime(&ms,device.begin,device.end)); computeMs=ms;
      } else {
        const auto start=Clock::now();
        for (uint32_t i=0;i<n;++i)
          costs[i]=score(i,h,k,input.data(),input.data()+4,input.data()+4+k*3);
        computeMs=serviceMs=elapsed(start);
      }
      const double times[2]={computeMs,serviceMs};
      if (fwrite(times,sizeof(double),2,stdout)!=2 ||
          fwrite(costs.data(),sizeof(float),n,stdout)!=n || fflush(stdout))
        throw std::runtime_error("Response write failed");
    }
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr,"rollout-worker: %s\n",e.what()); return 1;
  }
}
