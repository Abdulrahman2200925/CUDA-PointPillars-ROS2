#include <cstdio>
#include <iostream>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <visualization_msgs/msg/marker_array.hpp>

#include "cuda_pointpillars_ros/cuda_pp_ros.hpp"

using sensor_msgs::msg::PointCloud2;

typedef sensor_msgs::msg::PointCloud2 PointCloud2;

class MsgExchangeClass : public rclcpp::Node
{
private:
  /* data */
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_;

  void callback(const PointCloud2::SharedPtr msg){
    auto marker =  infer(msg);
    std::cout << "marker size: " << marker.markers.size() << std::endl;
    pub_->publish(marker);
  }
public:
  MsgExchangeClass():Node("pc_process")
  {
    // The test bag publishes "kitti/velo", not "rslidar_points" -- remapped
    // at launch with `ros2 bag play ... --remap kitti/velo:=rslidar_points`,
    // so the subscription name itself is left unchanged here.
    sub_ = this->create_subscription<PointCloud2>("rslidar_points", 10, std::bind(&MsgExchangeClass::callback, this, std::placeholders::_1));
    pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("objects_marker", 10);
  }
};


int main(int argc, char ** argv)
{
  Getinfo();
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MsgExchangeClass>());
  rclcpp::shutdown();
  return 0;
}
