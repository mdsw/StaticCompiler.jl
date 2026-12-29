# Code a library calls instead of carrying: a method instance whose code the loading process
# already has, compiled into its system image or a package image. The library's call goes through
# a slot, which the loader fills with that code's specialized entry point.

const CI_SPECPTR_SPECIALIZED = 0x01 # JL_CI_FLAGS_SPECPTR_SPECIALIZED: `specptr` takes the specialized signature
const CI_FROM_IMAGE = 0x04          # JL_CI_FLAGS_FROM_IMAGE: the code came from an image

"""
    ImageCode(mi, rettype)

A slot's target: the specialized entry point of `mi`'s code in the loading process, code that
returns `rettype` (the library's code relies on it).
"""
struct ImageCode
    mi::Core.MethodInstance
    rettype::Any
end

"""
    native_code_instance(mi, rettype; from = :any, world) -> CodeInstance or nothing

`mi`'s code instance in Julia's own cache, for `world`, with compiled code of the specialized
signature that returns `rettype`; with `from = :sysimage`, only code in the system image.
"""
function native_code_instance(mi::Core.MethodInstance, @nospecialize(rettype);
                              from::Symbol = :any, world::UInt = Base.get_world_counter())
    isdefined(mi, :cache) || return nothing
    ci = mi.cache
    while ci isa Core.CodeInstance
        if ci.owner === nothing && ci.rettype === rettype && ci.min_world <= world <= ci.max_world &&
           (ci.flags & CI_SPECPTR_SPECIALIZED) != 0 && ci.specptr != C_NULL &&
           (from === :any || (ci.flags & CI_FROM_IMAGE) != 0 && in_sysimage(ci.specptr))
            return ci
        end
        ci = isdefined(ci, :next) ? ci.next : nothing
    end
    return nothing
end

in_sysimage(p::Ptr{Cvoid}) = (m = module_of(p); m !== nothing && same_file(m, SYSIMAGE()))
