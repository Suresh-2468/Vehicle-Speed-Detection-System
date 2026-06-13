# Design and Implementation of a Camera-Based Vehicle Speed Detection System

## Overview

This project detects vehicles from traffic video footage, tracks their movement across consecutive frames, and estimates their speed in km/hr using computer vision techniques. The system processes video frames in real time and displays the calculated speed along with vehicle tracking information.

## Features

- Vehicle Detection using Haar Cascade Classifier
- Vehicle Tracking across consecutive frames
- Real-Time Speed Estimation
- Video-Based Traffic Monitoring
- Bounding Box Visualization
- Real-Time Speed Display

## Technologies Used

- Python
- OpenCV
- NumPy
- Haar Cascade Classifier
- Vehicle Tracking Algorithms

## Files
- Speed_check.py
- myhaar.xml
- requirements.txt

## Workflow

1. Capture video input.
2. Detect vehicles using Haar Cascade.
3. Track vehicle movement across frames.
4. Calculate displacement of vehicles.
5. Estimate vehicle speed.
6. Display speed and tracking results.

## Future Scope
- Vehicle Counting
- Overspeed Detection
- Smart Traffic Monitoring
- FPGA Implementation

## Output

The system detects vehicles from traffic video footage and estimates their speed in km/hr using computer vision techniques.