# DeepStream SDK with YOLO support
# Use DeepStream 7.0 devel image (includes CUDA development headers)
FROM nvcr.io/nvidia/deepstream:7.0-gc-triton-devel

# Set working directory
WORKDIR /app

# Set CUDA environment variables
ENV CUDA_VER=12.2
ENV PATH=/usr/local/cuda/bin:$PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Install Python dependencies
RUN apt-get update && \
    apt-get install -y python3-gi python3-dev python3-gst-1.0 \
    python-gi-dev git python3 python3-pip python3-opencv \
    libgstrtspserver-1.0-0 gstreamer1.0-rtsp \
    libgirepository1.0-dev gobject-introspection \
    gir1.2-gst-rtsp-server-1.0 wget \
    gstreamer1.0-libav \
    gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
    libcairo2-dev pkg-config python3-cairo \
    build-essential cmake && \
    rm -rf /var/lib/apt/lists/*

# Install Python packages (minimal dependencies, no Ultralytics)
RUN pip3 install --upgrade pip && \
    pip3 install numpy opencv-python pycairo PyGObject

# Install DeepStream Python bindings (pyds)
# DeepStream 7.0 corresponds to pyds 1.1.11
RUN cd /opt/nvidia/deepstream/deepstream/sources && \
    git clone https://github.com/NVIDIA-AI-IOT/deepstream_python_apps.git && \
    cd deepstream_python_apps && \
    wget https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/download/v1.1.11/pyds-1.1.11-py3-none-linux_x86_64.whl && \
    pip3 install pyds-1.1.11-py3-none-linux_x86_64.whl

# Clone DeepStream-Yolo repository (MIT License)
RUN cd /opt/nvidia/deepstream/deepstream/sources && \
    git clone https://github.com/marcoslucianops/DeepStream-Yolo.git

# Build the nvdsinfer_custom_impl_Yolo library
RUN cd /opt/nvidia/deepstream/deepstream/sources/DeepStream-Yolo && \
    CUDA_VER=12.2 make -C nvdsinfer_custom_impl_Yolo

# Copy application files
COPY . /app/

# Set Python path for DeepStream Python bindings
ENV PYTHONPATH=/opt/nvidia/deepstream/deepstream/sources/deepstream_python_apps:$PYTHONPATH
ENV LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib:$LD_LIBRARY_PATH
ENV GST_PLUGIN_PATH=/opt/nvidia/deepstream/deepstream/lib/gst-plugins:$GST_PLUGIN_PATH

# Create output directory
RUN mkdir -p /app/output /app/models

CMD ["/bin/bash"]
