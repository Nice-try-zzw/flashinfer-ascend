function(flashinfer_configure_kernel target)
  set(attention_root "${FI_INPUT_ROOT}/csrc/kernels/attention")
  foreach(stage IN ITEMS input_norm latent kv_epilogue)
    set(stage_root "${attention_root}/mla_qkv_prolog_${stage}")
    flashinfer_kernel_compile_options(${target}
      "-I${stage_root}/include" "-I${stage_root}/op_kernel")
  endforeach()
endfunction()
