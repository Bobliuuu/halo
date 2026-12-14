# Halo 1.3.0 trainer image (Hopper) with Halo's vLLM 0.32.0 engine image copied into an isolated venv, so one Modal
# container can serve the policy (vLLM) and train it (Halo) on separate GPUs. Nothing is installed; both sides are the
# published images' own files. Pattern from our opt-gpt-oss weight-sync lane.
FROM public.ecr.aws/whitecircle/halo:vllm-0.32.0 AS engine
FROM public.ecr.aws/whitecircle/halo:hopper-1.3.0
COPY --from=engine /usr/local/lib/python3.12/dist-packages /opt/vllm-venv/lib/python3.12/site-packages
COPY --from=engine /opt/vllm_patches /opt/vllm_patches
COPY --from=engine /opt/nccl_compat /opt/nccl_compat
RUN printf 'home = /usr/bin\ninclude-system-site-packages = false\nversion = 3.12\n' > /opt/vllm-venv/pyvenv.cfg \
    && mkdir -p /opt/vllm-venv/bin && ln -sf /usr/bin/python3.12 /opt/vllm-venv/bin/python
