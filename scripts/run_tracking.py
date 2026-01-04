#!/usr/bin/env python3
"""
DeepStream YOLO11m + NvDCF Tracking (FP16)
Performs object tracking using NvDCF tracker and outputs video

Usage:
    docker compose run --rm deepstream python3 /app/scripts/run_tracking.py
    docker compose run --rm deepstream python3 /app/scripts/run_tracking.py --input /app/input/your_video.mp4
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
tracked_objects = {}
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
    """Collect tracking statistics"""
    global frame_count, tracked_objects
    
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK
    
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            frame_count += 1
            
            l_obj = frame_meta.obj_meta_list
            while l_obj is not None:
                try:
                    obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
                    track_id = obj_meta.object_id
                    
                    if track_id not in tracked_objects:
                        tracked_objects[track_id] = {
                            'class': obj_meta.obj_label,
                            'frames': 1
                        }
                    else:
                        tracked_objects[track_id]['frames'] += 1
                    
                    # Add tracking ID to text
                    display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
                    display_meta.num_labels = 1
                    py_nvosd_text_params = display_meta.text_params[0]
                    py_nvosd_text_params.display_text = f"ID:{track_id} {obj_meta.obj_label}"
                    py_nvosd_text_params.x_offset = int(obj_meta.rect_params.left)
                    py_nvosd_text_params.y_offset = max(int(obj_meta.rect_params.top) - 10, 0)
                    py_nvosd_text_params.font_params.font_name = "Serif"
                    py_nvosd_text_params.font_params.font_size = 12
                    py_nvosd_text_params.font_params.font_color.set(1.0, 1.0, 0.0, 1.0)  # Yellow
                    py_nvosd_text_params.set_bg_clr = 1
                    py_nvosd_text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.5)  # Semi-transparent black
                    pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)
                    
                except StopIteration:
                    break
                try:
                    l_obj = l_obj.next
                except StopIteration:
                    break
                    
        except StopIteration:
            break
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
    
    # Progress display
    if frame_count % 100 == 0:
        print(f"\rProcessed: {frame_count} frames, Tracked: {len(tracked_objects)} objects", end='', flush=True)
    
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


def run_tracking(input_file, output_file, log_dir='/app/logs'):
    """Run FP16 YOLO11m + NvDCF tracking"""
    global frame_count, tracked_objects, log_file
    frame_count = 0
    tracked_objects = {}
    
    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # Generate log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f"tracking_{timestamp}.log"
    log_path = os.path.join(log_dir, log_filename)
    
    # Open log file
    log_file = open(log_path, 'w')
    
    Gst.init(None)
    
    # Configuration file paths
    pgie_config = '/app/configs/config_pgie.txt'
    tracker_config = '/app/configs/config_tracker_nvdcf.yml'
    
    header = f"""
{'='*60}
DeepStream YOLO11m + NvDCF Tracking (FP16)
Input: {input_file}
Output: {output_file}
Log file: {log_path}
{'='*60}
"""
    log_message(header)
    
    # Create pipeline
    pipeline = Gst.Pipeline()
    
    # Source
    source = Gst.ElementFactory.make("filesrc", "source")
    demux = Gst.ElementFactory.make("qtdemux", "demux")
    h264parser = Gst.ElementFactory.make("h264parse", "h264parser")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", "decoder")
    
    source.set_property('location', input_file)
    
    pipeline.add(source)
    pipeline.add(demux)
    pipeline.add(h264parser)
    pipeline.add(decoder)
    
    source.link(demux)
    demux.connect("pad-added", demux_pad_added, {'h264parser': h264parser})
    h264parser.link(decoder)
    
    # Streammux
    streammux = Gst.ElementFactory.make("nvstreammux", "mux")
    streammux.set_property('width', 1920)
    streammux.set_property('height', 1080)
    streammux.set_property('batch-size', 1)
    streammux.set_property('batched-push-timeout', 4000000)
    pipeline.add(streammux)
    
    sinkpad = streammux.get_request_pad("sink_0")
    srcpad = decoder.get_static_pad("src")
    srcpad.link(sinkpad)
    
    # PGIE (YOLO11m FP16)
    pgie = Gst.ElementFactory.make("nvinfer", "pgie")
    pgie.set_property('config-file-path', pgie_config)
    pipeline.add(pgie)
    
    # NvDCF Tracker
    tracker = Gst.ElementFactory.make("nvtracker", "tracker")
    tracker.set_property('ll-lib-file', '/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so')
    tracker.set_property('ll-config-file', tracker_config)
    tracker.set_property('tracker-width', 640)
    tracker.set_property('tracker-height', 480)
    tracker.set_property('display-tracking-id', 1)
    pipeline.add(tracker)
    
    # Video converter & OSD
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv")
    nvosd = Gst.ElementFactory.make("nvdsosd", "nvosd")
    nvosd.set_property('process-mode', 0)
    nvosd.set_property('display-text', 1)
    nvosd.set_property('display-bbox', 1)
    pipeline.add(nvvidconv)
    pipeline.add(nvosd)
    
    # Output encoding
    nvvidconv2 = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv2")
    capsfilter = Gst.ElementFactory.make("capsfilter", "capsfilter")
    caps = Gst.Caps.from_string("video/x-raw(memory:NVMM), format=I420")
    capsfilter.set_property("caps", caps)
    
    encoder = Gst.ElementFactory.make("nvv4l2h264enc", "encoder")
    encoder.set_property("bitrate", 8000000)
    encoder.set_property("iframeinterval", 30)
    
    h264parser_out = Gst.ElementFactory.make("h264parse", "h264parser_out")
    muxer = Gst.ElementFactory.make("mp4mux", "muxer")
    
    sink = Gst.ElementFactory.make("filesink", "sink")
    sink.set_property("location", output_file)
    sink.set_property("sync", 0)
    
    pipeline.add(nvvidconv2)
    pipeline.add(capsfilter)
    pipeline.add(encoder)
    pipeline.add(h264parser_out)
    pipeline.add(muxer)
    pipeline.add(sink)
    
    # Link elements
    streammux.link(pgie)
    pgie.link(tracker)
    tracker.link(nvvidconv)
    nvvidconv.link(nvosd)
    nvosd.link(nvvidconv2)
    nvvidconv2.link(capsfilter)
    capsfilter.link(encoder)
    encoder.link(h264parser_out)
    h264parser_out.link(muxer)
    muxer.link(sink)
    
    # Add probe
    osdsinkpad = nvosd.get_static_pad("sink")
    osdsinkpad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)
    
    # Run
    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)
    
    log_message("Starting pipeline...")
    start_time = time.time()
    pipeline.set_state(Gst.State.PLAYING)
    
    try:
        loop.run()
    except KeyboardInterrupt:
        log_message("\nInterrupted")
    
    pipeline.set_state(Gst.State.NULL)
    elapsed = time.time() - start_time
    
    # Class statistics
    class_counts = {}
    for info in tracked_objects.values():
        cls = info['class']
        class_counts[cls] = class_counts.get(cls, 0) + 1
    
    class_stats = "\nObjects by class:\n"
    for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        class_stats += f"  {cls}: {count}\n"
    
    # Results
    results = f"""
{'='*60}
TRACKING COMPLETE
{'='*60}
Processed frames: {frame_count}
Processing time: {elapsed:.2f} seconds
Average FPS: {frame_count/elapsed:.1f}
Total unique objects tracked: {len(tracked_objects)}
Output saved to: {output_file}
{class_stats}
{'='*60}
Log saved to: {log_path}
"""
    log_message(results)
    
    # Close log file
    if log_file:
        log_file.close()
        log_file = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='DeepStream YOLO11m + NvDCF Tracking (FP16)')
    parser.add_argument('--input', '-i', 
                       default='/app/input/sample_720p.mp4',
                       help='Input video file')
    parser.add_argument('--output', '-o', 
                       default='/app/output/tracking_result.mp4',
                       help='Output video file')
    parser.add_argument('--log-dir', '-l', default='/app/logs',
                        help='Directory to save log files')
    
    args = parser.parse_args()
    run_tracking(args.input, args.output, args.log_dir)
