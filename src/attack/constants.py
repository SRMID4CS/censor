"""Module constants shared by the reconstructor parts (image sizes per dataset, save interval).

Moved VERBATIM from inversefed/reconstruction_algorithms.py (tag tdsc-before-refactor-v1, 528f595) in Phase-1
step 6; that module re-exports every moved name, so legacy imports keep working. Proof: tests/attack/
test_reconstructor_split.py (each moved definition is AST-identical to the frozen copy and binds every global to
the same object as before) and the golden set (scripts/verify_refactor_equivalence.py: IDENTICAL).
"""


imsize_dict = {
    'ImageNet': 224, 'I128':128, 'I64': 64, 'I32':32,
    'CIFAR10':32, 'CIFAR100':32, 'CIFAR100_MM':224, 'FFHQ':512, 'FFHQ64':64,
    'CA256': 256, 'CA128': 128, 'CA64': 64, 'CA32': 32, 
    'PERM64': 64, 'PERM32': 32, 'IMAGENET_IO' : 64, 'OOD_IMAGENET' : 64,
    'OOD_FFHQ' : 64,
    'Coco' : 224, 'Coco_img' : 224,
    'Coco_txt' : 224, 'Flickr30k' : 224, 'Flickr30k_img' : 224, 'Flickr30k_txt' : 224,
}


save_interval=100
