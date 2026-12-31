// clmini.h: the part of OpenCL that the trainer needs, loaded from the driver at run time (no SDK). Constants and signatures as in CL/cl.h of Khronos
#pragma once
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
typedef struct _cl_platform_id* cl_platform_id; typedef struct _cl_device_id* cl_device_id; typedef struct _cl_context* cl_context; typedef struct _cl_command_queue* cl_command_queue; typedef struct _cl_mem* cl_mem; typedef struct _cl_program* cl_program; typedef struct _cl_kernel* cl_kernel; typedef struct _cl_event* cl_event;
typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong; typedef cl_uint cl_bool; typedef cl_ulong cl_bitfield;
#define CLF(ret, name, ...) typedef ret (__stdcall* name##_t) (__VA_ARGS__); static name##_t name;
CLF(cl_int, clGetPlatformIDs, cl_uint, cl_platform_id*, cl_uint*)
CLF(cl_int, clGetDeviceIDs, cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*)
CLF(cl_int, clGetDeviceInfo, cl_device_id, cl_uint, size_t, void*, size_t*)
CLF(cl_context, clCreateContext, const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*)
CLF(cl_command_queue, clCreateCommandQueue, cl_context, cl_device_id, cl_bitfield, cl_int*)
CLF(cl_mem, clCreateBuffer, cl_context, cl_bitfield, size_t, void*, cl_int*)
CLF(cl_int, clReleaseMemObject, cl_mem)
CLF(cl_program, clCreateProgramWithSource, cl_context, cl_uint, const char**, const size_t*, cl_int*)
CLF(cl_int, clBuildProgram, cl_program, cl_uint, const cl_device_id*, const char*, void*, void*)
CLF(cl_int, clGetProgramBuildInfo, cl_program, cl_device_id, cl_uint, size_t, void*, size_t*)
CLF(cl_kernel, clCreateKernel, cl_program, const char*, cl_int*)
CLF(cl_int, clSetKernelArg, cl_kernel, cl_uint, size_t, const void*)
CLF(cl_int, clGetKernelWorkGroupInfo, cl_kernel, cl_device_id, cl_uint, size_t, void*, size_t*)
CLF(cl_int, clEnqueueNDRangeKernel, cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*)
CLF(cl_int, clEnqueueWriteBuffer, cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*)
CLF(cl_int, clEnqueueReadBuffer, cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*)
CLF(cl_int, clEnqueueFillBuffer, cl_command_queue, cl_mem, const void*, size_t, size_t, size_t, cl_uint, const cl_event*, cl_event*)
CLF(cl_int, clFlush, cl_command_queue)
CLF(cl_int, clFinish, cl_command_queue)
CLF(cl_int, clWaitForEvents, cl_uint, const cl_event*)
CLF(cl_int, clReleaseEvent, cl_event)
CLF(cl_int, clGetEventProfilingInfo, cl_event, cl_uint, size_t, void*, size_t*)
static bool clLoad()
{
    HMODULE h = LoadLibraryA("OpenCL.dll"); if (!h) return false; bool ok = true;
#define G(name) ok = (name = (name##_t)(void*)GetProcAddress(h, #name)) != nullptr && ok;
    G(clGetPlatformIDs) G(clGetDeviceIDs) G(clGetDeviceInfo) G(clCreateContext) G(clCreateCommandQueue) G(clCreateBuffer) G(clReleaseMemObject) G(clCreateProgramWithSource) G(clBuildProgram) G(clGetProgramBuildInfo) G(clCreateKernel) G(clSetKernelArg)
    G(clGetKernelWorkGroupInfo) G(clEnqueueNDRangeKernel) G(clEnqueueWriteBuffer) G(clEnqueueReadBuffer) G(clEnqueueFillBuffer) G(clFlush) G(clFinish) G(clWaitForEvents) G(clReleaseEvent) G(clGetEventProfilingInfo)
#undef G
    return ok;
}
enum : cl_uint { CL_DEVICE_NAME = 0x102B, CL_DEVICE_VERSION = 0x102F, CL_DEVICE_EXTENSIONS = 0x1030, CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002, CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004, CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C, CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010,
    CL_DEVICE_GLOBAL_MEM_CACHE_SIZE = 0x101E, CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE = 0x101D, CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F, CL_DEVICE_LOCAL_MEM_SIZE = 0x1023, CL_DEVICE_OPENCL_C_VERSION = 0x103D, CL_PROGRAM_BUILD_LOG = 0x1183, CL_KERNEL_WORK_GROUP_SIZE = 0x11B0,
    CL_KERNEL_LOCAL_MEM_SIZE = 0x11B2, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE = 0x11B3, CL_PROFILING_COMMAND_START = 0x1282, CL_PROFILING_COMMAND_END = 0x1283 };
constexpr cl_bitfield CL_DEVICE_TYPE_GPU = 4, CL_QUEUE_PROFILING_ENABLE = 2, CL_MEM_READ_WRITE = 1, CL_MEM_COPY_HOST_PTR = 32;
