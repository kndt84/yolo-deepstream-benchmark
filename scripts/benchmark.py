#!/usr/bin/env python3
"""
DeepStream YOLO + Tracking Benchmark
Measures pure inference + tracking performance without video output

Usage:
    docker compose run --rm deepstream python3 /app/scripts/benchmark.py --model yolo11l --streams 10
"""

import sys
import gi
import time
import argparse
import os
from datetime import datetime

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

import pyds

# Global variables
frame_count = 0
start_time = 0
last_report_time = 0
last_report_frames = 0
log_file = None


def log_message(message, also_print=True):
    """Write message to log file and optionally print to console"""
    global log_file
    if also_print:
        print(message, flush=True)
    if log_file:
        log_file.write(message + '\n')
        log_file.flush()


def osd_sink_pad_buffer_probe(pad, info, u_data):
    """Frame counter probe"""
    global frame_count, last_report_time, last_report_frames
    
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK
    
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    
    while l_frame is not None:
        try:
            frame_count += 1
        except StopIteration:
            break
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
    
    # Display FPS every second
    current_time = time.time()
    if current_time - last_report_time >= 1.0:
        elapsed = current_time - last_report_time
        frames = frame_count - last_report_frames
        fps = frames / elapsed if elapsed > 0 else 0
        print(f"\rFrame: {frame_count:6d}, Current FPS: {fps:6.1f}", end='', flush=True)
        last_report_time = current_time
        last_report_frames = frame_count
    
    return Gst.PadProbeReturn.OK


def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        print("\nEnd-of-stream")
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        print(f"\nError: {err}")
        loop.quit()
    return True


def demux_pad_added(demux, pad, data):
    caps = pad.get_current_caps()
    if not caps:
        return
    structure = caps.get_structure(0)
    name = structure.get_name()
    if name.startswith("video/x-h264"):
        h264parser = data['h264parser']
        sinkpad = h264parser.get_static_pad("sink")
        if sinkpad and not sinkpad.is_linked():
            pad.link(sinkpad)


def run_benchmark(input_file, num_streams=1, tracker_type='nvdcf', model_type='yolo11m', log_dir='/app/logs'):
    """FP16 YOLO + Tracking Benchmark"""
    global frame_count, start_time, last_report_time, last_report_frames, log_file
    frame_count = 0
    
    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # Generate log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f"benchmark_{model_type}_{tracker_type}_{num_streams}stream_{timestamp}.log"
    log_path = os.path.join(log_dir, log_filename)
    
    # Open log file
    log_file = open(log_path, 'w')
    
    Gst.init(None)
    
    # Model configuration file paths
    pgie_configs = {
        'yolo11m': '/app/configs/config_pgie_yolo11m.txt',
        'yolo11l': '/app/configs/config_pgie_yolo11l.txt',
        'yolov9m': '/app/configs/config_pgie_yolov9m.txt',
        'yolov9c': '/app/configs/config_pgie_yolov9c.txt',
    }
    pgie_config = pgie_configs.get(model_type, pgie_configs['yolo11m'])
    
    # Tracker configuration
    tracker_configs = {
        'nvsort': '/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_tracker_NvSORT.yml',
        'nvdcf': '/app/configs/config_tracker_nvdcf.yml',
    }
    tracker_config = tracker_configs.get(tracker_type, tracker_configs['nvdcf'])
    
    header = f"""
{'='*60}
DeepStream {model_type.upper()} + {tracker_type.upper()} Tracking Benchmark
Input: {input_file}
Streams: {num_streams}
Log file: {log_path}
{'='*60}
"""
    log_message(header)
    
    # Create pipeline
    pipeline = Gst.Pipeline()
    
    # Streammux
    streammux = Gst.ElementFactory.make("nvstreammux", "mux")
    streammux.set_property('width', 1920)
    streammux.set_property('height', 1080)
    streammux.set_property('batch-size', num_streams)
    streammux.set_property('batched-push-timeout', 4000000)
    pipeline.add(streammux)
    
    # Multi-stream support
    for i in range(num_streams):
        source = Gst.ElementFactory.make("filesrc", f"source_{i}")
        demux = Gst.ElementFactory.make("qtdemux", f"demux_{i}")
        h264parser = Gst.ElementFactory.make("h264parse", f"h264parser_{i}")
        decoder = Gst.ElementFactory.make("nvv4l2decoder", f"decoder_{i}")
        
        source.set_property('location', input_file)
        
        pipeline.add(source)
        pipeline.add(demux)
        pipeline.add(h264parser)
        pipeline.add(decoder)
        
        source.link(demux)
        demux.connect("pad-added", demux_pad_added, {'h264parser': h264parser})
        h264parser.link(decoder)
        
        sinkpad = streammux.get_request_pad(f"sink_{i}")
        srcpad = decoder.get_static_pad("src")
        srcpad.link(sinkpad)
    
    # PGIE (Primary GPU Inference Engine)
    pgie = Gst.ElementFactory.make("nvinfer", "pgie")
    pgie.set_property('config-file-path', pgie_config)
    pipeline.add(pgie)
    
    # Tracker
    tracker = Gst.ElementFactory.make("nvtracker", "tracker")
    tracker.set_property('ll-lib-file', '/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so')
    tracker.set_property('ll-config-file', tracker_config)
    tracker.set_property('tracker-width', 640)
    tracker.set_property('tracker-height', 480)
    tracker.set_property('display-tracking-id', 1)
    pipeline.add(tracker)
    
    # Video converter & OSD (lightweight settings)
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv")
    nvosd = Gst.ElementFactory.make("nvdsosd", "nvosd")
    nvosd.set_property('process-mode', 0)
    nvosd.set_property('display-text', 0)  # Disable text rendering
    nvosd.set_property('display-bbox', 0)  # Disable bounding box rendering
    pipeline.add(nvvidconv)
    pipeline.add(nvosd)
    
    # Fake sink (no output)
    sink = Gst.ElementFactory.make("fakesink", "sink")
    sink.set_property("sync", 0)
    sink.set_property("async", 0)
    pipeline.add(sink)
    
    # Link elements
    streammux.link(pgie)
    pgie.link(tracker)
    tracker.link(nvvidconv)
    nvvidconv.link(nvosd)
    nvosd.link(sink)
    
    # Add probe
    osdsinkpad = nvosd.get_static_pad("sink")
    osdsinkpad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)
    
    # Run
    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)
    
    log_message("Starting benchmark...")
    start_time = time.time()
    last_report_time = start_time
    last_report_frames = 0
    pipeline.set_state(Gst.State.PLAYING)
    
    try:
        loop.run()
    except KeyboardInterrupt:
        log_message("\nInterrupted")
    
    pipeline.set_state(Gst.State.NULL)
    elapsed = time.time() - start_time
    
    # Results
    results = f"""

{'='*60}
Benchmark Results
{'='*60}
Total frames processed: {frame_count}
Total time: {elapsed:.2f} seconds
Average FPS: {frame_count/elapsed:.1f}
FPS per stream: {frame_count/elapsed/num_streams:.1f}
{'='*60}
Log saved to: {log_path}
"""
    log_message(results)
    
    # Close log file
    if log_file:
        log_file.close()
        log_file = None
    
    return frame_count / elapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='DeepStream YOLO + Tracking Benchmark')
    parser.add_argument('--input', '-i',
                       default='/app/input/sample_720p.mp4',
                       help='Input video file')
    parser.add_argument('--streams', '-s', type=int, default=1,
                       help='Number of parallel streams')
    parser.add_argument('--tracker', '-t', default='nvdcf',
                       choices=['nvsort', 'nvdcf'],
                       help='Tracker type (nvsort or nvdcf)')
    parser.add_argument('--model', '-m', default='yolo11m',
                        choices=['yolo11m', 'yolo11l', 'yolov9m', 'yolov9c'],
                        help='YOLO model type (yolo11m, yolo11l, yolov9m, or yolov9c)')
    parser.add_argument('--log-dir', '-l', default='/app/logs',
                        help='Directory to save log files')
    
    args = parser.parse_args()
    run_benchmark(args.input, args.streams, args.tracker, args.model, args.log_dir)
