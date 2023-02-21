FROM nvidia/cuda:11.7.1-devel-ubuntu22.04
FROM python:3.10.9
RUN apt-get update && rm -rf /var/lib/apt/lists/*

ARG USER_ID
ARG GROUP_ID
RUN addgroup --gid $GROUP_ID user
RUN adduser --disabled-password --gecos '' --uid $USER_ID --gid $GROUP_ID user
USER user

RUN pip install --upgrade pip
RUN pip3 install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu116
ADD requirements.txt requirements.txt
RUN pip3 install --no-cache-dir --user -r requirements.txt
CMD ["bash"]
