# Thread-state offsets in code libraries: the allocation pools and `gc_state`.
#
# Allocation pool offsets. Julia's code generation passes `jl_gc_small_alloc`
# the byte offset of an allocation pool in the thread state (`jl_tls_states_t`), a constant
# from the C headers of the Julia that compiles. Its layout differs between machines (the
# thread state's cache-line alignment is 128 bytes on Apple silicon and 64 elsewhere, which
# moves the pools by 192 bytes) and can change between Julia builds. So a code library reads
# each pool offset from a slot, which the loading process fills from its own Julia.

const SMALL_ALLOC = ("ijl_gc_small_alloc", "jl_gc_small_alloc")
const POOL_OFFSET_PREFIX = "jl_gc_pool_offset_"

"""
    pool_offset_slots!(mod, windows) -> Vector{GPUCompiler.Relocation}

Replace the constant pool offset of every `jl_gc_small_alloc` call in `mod` with a load from a
slot, one per object size, and return the slots' records. A slot's target is
`CGlobalRef(:jl_gc_pool_offset_<size>)`, which names no C global of the runtime:
[`code_library_slot_word`](@ref) resolves it.
"""
function pool_offset_slots!(mod::LLVM.Module, windows::Bool)
    records = GPUCompiler.Relocation[]
    slots = Dict{Int,LLVM.GlobalVariable}()
    i64 = LLVM.Int64Type()
    for name in SMALL_ALLOC
        f = get(LLVM.functions(mod), name, nothing)
        f === nothing && continue
        for use in collect(LLVM.uses(f))
            call = LLVM.user(use)
            where = call isa LLVM.Instruction ? LLVM.name(LLVM.parent(LLVM.parent(call))) : "?"
            (call isa LLVM.CallInst && LLVM.called_operand(call) == f) ||
                error("$name is used other than by a call, in $where")
            args = LLVM.arguments(call)
            offset, size = args[2], args[3]
            (offset isa LLVM.ConstantInt && size isa LLVM.ConstantInt) ||
                error("$name with a pool offset or size that isn't a constant, in $where")
            osize = convert(Int, size)
            gv = get!(slots, osize) do
                slot = POOL_OFFSET_PREFIX * string(osize)
                gv = LLVM.GlobalVariable(mod, i64, slot)
                LLVM.initializer!(gv, LLVM.null(i64))
                gv.externally_initialized = true
                LLVM.linkage!(gv, LLVM.API.LLVMWeakODRLinkage)
                LLVM.visibility!(gv, LLVM.API.LLVMProtectedVisibility)
                windows && LLVM.dllstorage!(gv, LLVM.API.LLVMDLLExportStorageClass)
                push!(records, GPUCompiler.Relocation(GPUCompiler.SlotSite, slot, 0,
                                                      GPUCompiler.CGlobalRef(Symbol(slot))))
                gv
            end
            LLVM.@dispose builder = LLVM.IRBuilder() begin
                LLVM.position!(builder, LLVM.before(call))
                word = LLVM.load!(builder, i64, gv, "pool_offset")
                LLVM.alignment!(word, 8)
                LLVM.metadata(word)[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
                LLVM.API.LLVMSetOperand(call, 1, LLVM.trunc!(builder, word, LLVM.value_type(offset)))
            end
        end
    end
    isempty(slots) || union!(mod.used, collect(values(slots)))
    return records
end

"""
    code_library_slot_word(target) -> UInt

The word that belongs in a slot of a [`CodeLibrary`](@ref), in the current Julia process: an
allocation pool offset for `CGlobalRef(:jl_gc_pool_offset_<size>)`, which Julia's code
generation itself gets from `jl_gc_classify_pools`; otherwise what
`GPUCompiler.resolve_relocation_target` gives. `CGlobalRef(:jl_gc_state_offset)` gets the
offset of `gc_state` in the thread state, measured (see `gc_state_offset`).
"""
function code_library_slot_word(target::GPUCompiler.CGlobalRef)
    s = String(target.symbol)
    if target.library === nothing && target.offset == 0 && startswith(s, POOL_OFFSET_PREFIX)
        return UInt(pool_offset(parse(Int, s[ncodeunits(POOL_OFFSET_PREFIX)+1:end])))
    elseif target.library === nothing && target.offset == 0 && s == GC_STATE_OFFSET
        return UInt(gc_state_offset())
    end
    return GPUCompiler.resolve_relocation_target(target)
end
code_library_slot_word(target::GPUCompiler.JuliaValueRef) = GPUCompiler.resolve_relocation_target(target)

# The offset of the pool for objects of `osize` bytes (the tag included) in this process's
# thread state. Refused if this Julia has no pool of that size: its size classes differ from
# those of the Julia that compiled the library.
function pool_offset(osize::Int)
    o = Ref{Cint}(0)
    offset = ccall(:jl_gc_classify_pools, Cint, (Csize_t, Ptr{Cint}), osize - sizeof(Ptr{Cvoid}), o)
    (offset >= 0 && o[] == osize) || error("This Julia has no allocation pool for $osize-byte objects")
    return Int(offset)
end

# `gc_state`. A GC-safe `ccall` (`@ccall gc_safe=true ...`) sets the thread's `gc_state` before
# the call and restores it after; Julia's code generation addresses it as a constant offset from
# the thread state (`ptls`), which moves with the same cache-line alignment as the pools (128 on
# x86-64 and AArch64 Linux, 256 on arm64 macOS). No function of Julia's gives that offset (its
# helpers are inline in the headers), so `gc_state_offset` measures it.

const GC_STATE_OFFSET = "jl_gc_state_offset"
const PTLS_SAFEPOINT = 16 # `ptls->safepoint`: the same on every 64-bit system, left as it is

"""
    gc_state_offset() -> Int

The offset of `gc_state` in this process's thread state, measured. `gc_state` is cache-line
aligned and 0 ("unsafe") while Julia code runs, 2 ("safe") during a GC-safe `ccall`; so it is the
one aligned byte that reads 0 here and 2 from inside a GC-safe `ccall` (of `memchr`, which Julia
calls as a C function; a `memcpy` would become LLVM's intrinsic, without the GC-safe transition).
"""
function gc_state_offset()
    ptls = ccall(:jl_get_ptls_states, Ptr{UInt8}, ())
    hits = [k for k in 0:64:1023 if unsafe_load(ptls + k) == 0x00 &&
            (@ccall gc_safe = true memchr((ptls + k)::Ptr{UInt8}, 2::Cint, 1::Csize_t)::Ptr{Cvoid}) != C_NULL]
    length(hits) == 1 || error("Can't find gc_state in the thread state (candidates: $hits)")
    return hits[1]
end

# The task's GC stack, as Julia's code generation gets it: a call of the getter in the slot
# `jl_pgcstack_func_slot`, or that merged with the fast path's value (`phi`)
is_pgcstack(v) = (v isa LLVM.CallInst && (c = LLVM.called_operand(v); c isa LLVM.LoadInst &&
                     (g = LLVM.operands(c)[1]; g isa LLVM.GlobalVariable && occursin("pgcstack_func_slot", LLVM.name(g))))) ||
                 (v isa LLVM.PHIInst && any(((x, _),) -> is_pgcstack(x), LLVM.incoming(v)))
# The thread state, as Julia's code generation loads it: `load ptr, (getelementptr i8, %pgcstack, 16)`
is_ptls_load(v) = v isa LLVM.LoadInst && (g = LLVM.operands(v)[1]; g isa LLVM.GetElementPtrInst &&
    length(LLVM.operands(g)) == 2 && is_pgcstack(LLVM.operands(g)[1]) &&
    (c = LLVM.operands(g)[2]; c isa LLVM.ConstantInt && convert(Int, c) == 16))

"""
    gc_state_slot!(mod, windows) -> Vector{GPUCompiler.Relocation}

Replace the constant offset of every `getelementptr` from the thread state to `gc_state` with a
load from the slot `jl_gc_state_offset`, and return its record (none if no code sets `gc_state`).
Any other constant offset into the thread state, besides the safepoint's, is refused: the
library would address a field whose place it can't know.
"""
function gc_state_slot!(mod::LLVM.Module, windows::Bool)
    host = gc_state_offset() # this Julia's, which compiled the module
    i64 = LLVM.Int64Type()
    gv = nothing
    for f in LLVM.functions(mod), bb in LLVM.blocks(f), inst in collect(LLVM.instructions(bb))
        inst isa LLVM.GetElementPtrInst || continue
        ops = LLVM.operands(inst)
        (length(ops) == 2 && is_ptls_load(ops[1]) && ops[2] isa LLVM.ConstantInt) || continue
        offset = convert(Int, ops[2])
        offset == PTLS_SAFEPOINT && continue
        offset == host || error("A field of the thread state at offset $offset (not gc_state, $host), in $(LLVM.name(f))")
        if gv === nothing
            gv = LLVM.GlobalVariable(mod, i64, GC_STATE_OFFSET)
            LLVM.initializer!(gv, LLVM.null(i64))
            gv.externally_initialized = true
            LLVM.linkage!(gv, LLVM.API.LLVMWeakODRLinkage)
            LLVM.visibility!(gv, LLVM.API.LLVMProtectedVisibility)
            windows && LLVM.dllstorage!(gv, LLVM.API.LLVMDLLExportStorageClass)
            push!(mod.used, gv)
        end
        LLVM.@dispose builder = LLVM.IRBuilder() begin
            LLVM.position!(builder, LLVM.before(inst))
            word = LLVM.load!(builder, i64, gv, "gc_state_offset")
            LLVM.alignment!(word, 8)
            LLVM.metadata(word)[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
            LLVM.API.LLVMSetOperand(inst, 1, word)
        end
    end
    gv === nothing && return GPUCompiler.Relocation[]
    return [GPUCompiler.Relocation(GPUCompiler.SlotSite, GC_STATE_OFFSET, 0, GPUCompiler.CGlobalRef(Symbol(GC_STATE_OFFSET)))]
end
