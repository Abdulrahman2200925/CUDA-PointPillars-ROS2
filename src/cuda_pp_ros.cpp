#include "cuda_pointpillars_ros/cuda_pp_ros.hpp"
#include "cuda_runtime.h"
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <visualization_msgs/msg/marker_array.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <cmath>

#include <cstdio>
#include <cstring>
#include <vector>

#include "params.h"
#include "pointpillar.h"

#include <rclcpp/rclcpp.hpp>

std::string Model_File = "/workspace/downloads/CUDA-PointPillars-ROS2/model/pointpillar.onnx";

// The KITTI-trained model expects intensity roughly in [0, 1]. This bag's
// 4th point channel ("reflectivity", RoboSense/Livox-style driver naming) is
// encoded as [0, 255], so it must be rescaled before reaching the network.
constexpr float REFLECTIVITY_SCALE = 255.0f;

void Getinfo(void)
{
  cudaDeviceProp prop;

  int count = 0;
  cudaGetDeviceCount(&count);
  printf("\nGPU has cuda devices: %d\n", count);
  for (int i = 0; i < count; ++i) {
    cudaGetDeviceProperties(&prop, i);
    printf("----device id: %d info----\n", i);
    printf("  GPU : %s \n", prop.name);
    printf("  Capbility: %d.%d\n", prop.major, prop.minor);
    printf("  Global memory: %luMB\n", prop.totalGlobalMem >> 20);
    printf("  Const memory: %luKB\n", prop.totalConstMem  >> 10);
    printf("  SM in a block: %luKB\n", prop.sharedMemPerBlock >> 10);
    printf("  warp size: %d\n", prop.warpSize);
    printf("  threads in a block: %d\n", prop.maxThreadsPerBlock);
    printf("  block dim: (%d,%d,%d)\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("  grid dim: (%d,%d,%d)\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
  }
  printf("\n");
}

visualization_msgs::msg::MarkerArray infer(sensor_msgs::msg::PointCloud2::SharedPtr msg){
  cudaEvent_t start, stop;
  float elapsedTime = 0.0f;
  cudaStream_t stream = NULL;

  checkCudaErrors(cudaEventCreate(&start));
  checkCudaErrors(cudaEventCreate(&stop));
  checkCudaErrors(cudaStreamCreate(&stream));

  Params params_;
  std::vector<Bndbox> nms_pred;
  nms_pred.reserve(100);

  PointPillar pointpillar(Model_File, stream);

  // ---- Point-field parsing (FIX_PLAN.md §3, Phase 2c) ----
  // The previous code cast msg->data straight to float4*, assuming exactly
  // 4 packed float32 fields (x,y,z,intensity) with point_step == 16. The
  // real bag's cloud has fields x,y,z,reflectivity,tag where "tag" is a
  // trailing uint8 -- so point_step is NOT 16, and the 4th channel is named
  // "reflectivity", not "intensity". We look up every field's byte offset
  // by name (never assume an order or a fixed stride) and walk the buffer
  // using msg->point_step as read from the message itself.
  int x_offset = -1, y_offset = -1, z_offset = -1, intensity_offset = -1;
  for (const auto &field : msg->fields) {
    if (field.name == "x") x_offset = field.offset;
    else if (field.name == "y") y_offset = field.offset;
    else if (field.name == "z") z_offset = field.offset;
    else if (field.name == "intensity") intensity_offset = field.offset;
  }
  if (intensity_offset < 0) {
    // RoboSense/Livox-style drivers (incl. this bag) name the 4th channel
    // "reflectivity" instead of "intensity" -- accept either.
    for (const auto &field : msg->fields) {
      if (field.name == "reflectivity") { intensity_offset = field.offset; break; }
    }
  }
  if (x_offset < 0 || y_offset < 0 || z_offset < 0 || intensity_offset < 0) {
    std::cerr << "infer(): PointCloud2 is missing x/y/z/intensity(or reflectivity) fields; dropping message." << std::endl;
    return visualization_msgs::msg::MarkerArray();
  }

  const size_t point_step = msg->point_step;
  const size_t points_size = (point_step > 0) ? (msg->data.size() / point_step) : 0;

  // Repack into a fresh, tightly-packed float32 x4 buffer (x, y, z,
  // reflectivity/255) with stride exactly 16 bytes -- the CUDA preprocess
  // kernel (preprocess_kernels.cu) genuinely expects packed float4 input,
  // so we fix the data we hand it rather than the kernel itself.
  std::vector<float> packed_points(points_size * 4);
  for (size_t i = 0; i < points_size; ++i) {
    const uint8_t *point_ptr = msg->data.data() + i * point_step;
    float x, y, z, reflectivity;
    std::memcpy(&x, point_ptr + x_offset, sizeof(float));
    std::memcpy(&y, point_ptr + y_offset, sizeof(float));
    std::memcpy(&z, point_ptr + z_offset, sizeof(float));
    std::memcpy(&reflectivity, point_ptr + intensity_offset, sizeof(float));
    packed_points[i * 4 + 0] = x;
    packed_points[i * 4 + 1] = y;
    packed_points[i * 4 + 2] = z;
    packed_points[i * 4 + 3] = reflectivity / REFLECTIVITY_SCALE;
  }

  float *points_data = nullptr;
  unsigned int points_data_size = points_size * 4 * sizeof(float);

  checkCudaErrors(cudaMallocManaged((void **)&points_data, points_data_size));
  checkCudaErrors(cudaMemcpy(points_data, packed_points.data(), points_data_size, cudaMemcpyDefault));
  checkCudaErrors(cudaDeviceSynchronize());

  cudaEventRecord(start, stream);

  pointpillar.doinfer(points_data, points_size, nms_pred);
  cudaEventRecord(stop, stream);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&elapsedTime, start, stop);
  // std::cout<<"TIME: pointpillar: "<< elapsedTime <<" ms." <<std::endl;

  checkCudaErrors(cudaFree(points_data));

  // std::cout<<"Bndbox objs: "<< nms_pred.size()<<std::endl;
  std::cout<<"Bndbox objs: "<< nms_pred.size()<<std::endl;
  if (nms_pred.size() > 0) {
    std::cout<< nms_pred[0].id <<std::endl;
    std::cout<< nms_pred[0].x <<std::endl;
    std::cout<< nms_pred[0].y <<std::endl;
    std::cout<< nms_pred[0].z <<std::endl;
    std::cout <<nms_pred[0].score <<std::endl;
  }


  checkCudaErrors(cudaEventDestroy(start));
  checkCudaErrors(cudaEventDestroy(stop));
  checkCudaErrors(cudaStreamDestroy(stream));

  // ---- Frame fix (FIX_PLAN.md, Phase 2b finding) ----
  // Markers must share the same frame as the incoming cloud (this bag uses
  // "velo_link"); a hardcoded "/rslidar" has no TF link to the cloud's
  // frame, so RViz reports MarkerArray Status: Error and boxes don't align
  // with the points. Read the frame straight from the message, and strip
  // any leading slash since ROS 2 frame ids should not have one.
  std::string marker_frame_id = msg->header.frame_id;
  if (!marker_frame_id.empty() && marker_frame_id.front() == '/') {
    marker_frame_id.erase(0, 1);
  }

  visualization_msgs::msg::MarkerArray objs;
  visualization_msgs::msg::Marker obj;
  int marker_id=0;
  for (auto &pred : nms_pred) {
  
    
    obj.header.frame_id = marker_frame_id;
    obj.header.stamp = msg->header.stamp;
    obj.ns = "objects";
    obj.id = marker_id++;
    obj.type = visualization_msgs::msg::Marker::CUBE;
    obj.action = visualization_msgs::msg::Marker::ADD;
    obj.pose.position.x = pred.x;
    obj.pose.position.y = pred.y;
    obj.pose.position.z = pred.z;
    obj.pose.orientation.x = 0.0;
    // obj.pose.orientation.x = cos(pred.rt / 2.0);
    obj.pose.orientation.y = 0.0;
    obj.pose.orientation.z = 0.0;
    obj.pose.orientation.w = 1.0;
    // obj.pose.orientation.w = sin(pred.rt / 2.0);

    obj.scale.x = pred.l;
    obj.scale.y = pred.w;
    obj.scale.z = pred.h;
    obj.color.a = 0.5;
    obj.color.r = 1.0;
    obj.color.g = 0.0;
    obj.color.b = 0.0;
    objs.markers.push_back(obj);

    std::cout << "id: " << pred.id << " x: " << pred.x << " y: " << pred.y << " z: " << pred.z << " score: " << pred.score << std::endl;
  }

  nms_pred.clear();

  return objs;
}
