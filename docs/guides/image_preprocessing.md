# Image preprocessing

Custom input transformations are expressed in [DGL](../dgl.md). Native CLI and
C API generation use the model's default canvas and reference-image rules.
The former `--image-preprocess` flag, server `image_preprocess` field and C API
`image_preprocess.rules` option have been removed. Express their transformations
in DGL instead. `--ref-image-args` and `ref_image_args` have also been removed.

Use tensor operations to make the transformations visible in the program:

```dgl
image = image::load("input.png")
cropped = tensor::crop(image, start = [32, 16], size = [512, 384], axes = [1, 2])
resized = tensor::interpolate(cropped, size = [768, 512], axes = [1, 2], mode = "lanczos")
pixels = image::to_f32(resized)
```

For a mask, use `mode = "nearest_exact"` when resizing and explicitly convert to
the expected mask layout. For an edge hint, use `image::canny(image)` and pass
the result to the ControlNet workflow. `tensor::pad`, `tensor::crop` and
`tensor::interpolate` can express fitting, padding and aspect-ratio handling.

These operations do not disable mandatory VAE or vision-encoder constraints.
Prepare an input that already satisfies those constraints to avoid automatic
alignment. Different encoders may receive different prepared tensors.

## Reference size cap

Use `--ref-max-side N` to cap each `-r` reference without changing the output
dimensions. `N` must be an integer from 0 to 8192. The default, `0`, keeps the
model's normal reference resizing. A positive cap replaces that resizing with
antialiased Lanczos downsampling only when needed. It preserves aspect ratio
without cropping or enlarging the source content.
RGBA downsampling uses premultiplied alpha so transparent colors do not bleed
into visible edges.

The effective cap rounds down to a multiple of the required reference
alignment. The right and bottom edges are replicated to reach that alignment,
including for references already within the cap. Qwen Image, Edit and Layered
use 16 pixels; Qwen Image 2.1 and MiniMax-H3 image models use 32. Other models
use the VAE alignment where needed. A nonzero cap smaller than the required
alignment is rejected if the request contains references. A vision encoder may
still resize internally, independently of this reference preparation.

Set `ref_max_side` on image requests to the native or SDAPI server routes.
In OpenAI-compatible requests, put it in
`<sd_cpp_extra_args>{"ref_max_side":768}</sd_cpp_extra_args>` in the prompt.
SDAPI prompt extras override the top-level field; omission retains the server
default. In the C API, call `sd_opt_set_int(image_opt, "ref_max_side", 768)`.

In a DGL script, cap the decoded U8 image before passing the same aligned
pixels to the relevant encoders:

```dgl
reference = image::load("reference.png")
capped = image::cap_reference(reference, max_side = 768, alignment = 32)
pixels = image::to_f32(capped, channels = 4)
```

See the [editing guide](edit.md), the
[ControlNet example](../../dgl-templates/sd/sd1-5-controlnet.dgl), and the
[built-in catalog](../dgl-builtins.md) for complete interfaces.
