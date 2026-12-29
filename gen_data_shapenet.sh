python gen_data_shapenet.py \
    --strategy default \
    --categories 03001627 \
    --max-splats 1728 \
    --resolutions 32 \
    --train-steps 10000 \
    --grow-stop-iter 5000 \
    --gpu-id 0 \
    --scenes-per-gpu 1

# python gen_data_shapenet.py \
#     --strategy default \
#     --categories 03001627 \
#     --max-splats 4096 \
#     --resolutions 128 \
#     --train-steps 15000 \
#     --gpu-id 0 \
#     --scenes-per-gpu 1

# python gen_data_shapenet.py \
#     --strategy default \
#     --categories 03001627 \
#     --max-splats 32768 \
#     --resolutions 512 \
#     --train-steps 30000 \
#     --gpu-id 0 \
#     --scenes-per-gpu 1
