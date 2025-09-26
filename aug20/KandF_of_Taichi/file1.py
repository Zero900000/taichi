import taichi as ti

ti.init(arch=ti.cpu)


@ti.func
def inv_square(x):  # A Taichi function
    return 1.0 / (x * x)


@ti.kernel
def partial_sum(n: int) -> float:  # A kernel """the "-> float" is required in taichi for it to run IF it has a return
    # statement"""
    total = 0.0
    for i in range(1, n + 1):
        total += inv_square(n)
    return total


print(partial_sum(1000))


"""NESTED STRUCT ARGUMENTS (struct arguments is a way to pass groups of related values like vectors, matrices, 
or other structs into a kernel)"""

# R = Rotation
# T = Translation
# x = position vector
# trans = struct of transform_type
transform_type = ti.types.struct(R=ti.math.mat3, T=ti.math.vec3)
pos_type = ti.types.struct(x=ti.math.vec3, trans=transform_type)

@ti.kernel
def kernel_with_nested_struct_arg(p: pos_type) -> ti.math.vec3:
    return p.trans.R @ p.x + p.trans.T

trans = transform_type(ti.math.mat3(1), [1, 1, 1])
p = pos_type(x=[1, 1, 1], trans=trans)
print(kernel_with_nested_struct_arg(p))  # [4., 4., 4.]

