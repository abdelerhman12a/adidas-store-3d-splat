set -x
cd /content
wget -q -O frames.zip https://github.com/abdelerhman12a/adidas-store-3d-splat/raw/main/8-frames.zip
mkdir -p ws/input && unzip -q -o frames.zip -d ws/input
ls ws/input | wc -l
apt-get install -y -qq colmap xvfb > /dev/null 2>&1
export QT_QPA_PLATFORM=offscreen
cd ws
colmap feature_extractor --database_path db.db --image_path input --ImageReader.single_camera 1 --ImageReader.camera_model SIMPLE_RADIAL --SiftExtraction.use_gpu 0 --SiftExtraction.max_image_size 1600
colmap sequential_matcher --database_path db.db --SiftMatching.use_gpu 0 --SequentialMatching.overlap 12
mkdir -p sparse
colmap mapper --database_path db.db --image_path input --output_path sparse
ls sparse
colmap image_undistorter --image_path input --input_path sparse/0 --output_path /content/dense --output_type COLMAP
mkdir -p /content/dense/sparse/0
mv /content/dense/sparse/*.bin /content/dense/sparse/0/ 2>/dev/null
ls /content/dense /content/dense/sparse/0
echo COLMAP_DONE
cd /content
git clone -q --recursive https://github.com/graphdeco-inria/gaussian-splatting
cd gaussian-splatting
pip -q install plyfile
for f in submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu submodules/simple-knn/simple_knn.cu submodules/simple-knn/spatial.cu; do
  [ -f $f ] && sed -i '1i #include <cstdint>\n#include <cstddef>' $f
done
export NVCC_PREPEND_FLAGS='-include cstdint'
pip -q install --no-build-isolation submodules/diff-gaussian-rasterization submodules/simple-knn
python - <<'PY'
p='train.py'
s=open(p).read()
key="loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))"
assert key in s
add = key + """
        import torch as _t
        _sc = gaussians.get_scaling
        _mx = _sc.max(dim=1).values; _mn = _sc.min(dim=1).values
        loss = loss + 0.01 * _t.clamp(_mx/(_mn+1e-6) - 10.0, min=0.0).mean() + 0.001 * gaussians.get_opacity.mean()"""
s=s.replace(key, add)
open(p,'w').write(s)
PY
echo BUILD_DONE
python train.py -s /content/dense -m /content/out --iterations 20000 --test_iterations 20000 --save_iterations 20000 --densify_until_iter 10000 --densify_grad_threshold 0.0004 --densification_interval 200 --percent_dense 0.005 --sh_degree 1 --eval
echo TRAIN_DONE
