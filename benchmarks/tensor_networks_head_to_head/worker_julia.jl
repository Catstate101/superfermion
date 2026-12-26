# Julia benchmark worker for ITensor/ITensorMPS (engine=itensor) and
# ITensorNetworks (engine=itensor_ttn). JSON-lines protocol mirrors worker.py.

using ITensors
using ITensorMPS
using ITensorNetworks
using NamedGraphs
using LinearAlgebra
using JSON

# Suppress multi-index order warnings/tracebacks (large dense contractions).
ITensors.disable_warn_order()

const PREFIX = "@@BENCH@@"
const PROTOCOL_VERSION = "sf-tn-h2h-v1"

struct NotOffered <: Exception
    msg::String
end

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

function real_scalar(x)
    if x isa Number
        return Float64(real(x))
    elseif x isa AbstractArray
        return Float64(real(first(x)))
    else
        try
            return Float64(real(scalar(x)))
        catch
            return Float64(real(x[]))
        end
    end
end

function rss_info()
    try
        mb = round(Float64(Sys.maxrss()) / 2^20, digits=3)
        return Dict{String, Any}("rss_mb" => mb, "peak_rss_mb" => mb)
    catch
        return Dict{String, Any}("rss_mb" => nothing, "peak_rss_mb" => nothing)
    end
end

function pkg_version(mod)
    try
        v = pkgversion(mod)
        return v === nothing ? nothing : string(v)
    catch
        return nothing
    end
end

function engine_info(engine)
    return Dict{String, Any}(
        "engine" => engine,
        "framework" => engine == "itensor_ttn" ? "ITensorNetworks" : "ITensorMPS",
        "version" => engine == "itensor_ttn" ? pkg_version(ITensorNetworks) : pkg_version(ITensorMPS),
        "itensors_version" => pkg_version(ITensors),
        "itensornetworks_version" => pkg_version(ITensorNetworks),
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
    )
end

function needed_metrics(row)
    s = Set{String}()
    for c in get(row, "checks", Any[])
        push!(s, String(c["metric"]))
    end
    at = get(row, "accuracy_target", nothing)
    if at !== nothing
        push!(s, String(at["metric"]))
    end
    return s
end

function load_ref(inputs::String, rel::String)
    raw = read(joinpath(inputs, rel))
    return collect(reinterpret(ComplexF64, raw))
end

function normalized_probs(v::AbstractVector)
    a = abs2.(v)
    s = sum(a)
    return s > 0 ? a ./ s : a
end

function norm_sq(v::AbstractVector)
    return Float64(real(dot(v, v)))
end

function normalized_fidelity(ref::AbstractVector, v::AbstractVector)
    na = norm(ref)
    nb = norm(v)
    (na == 0 || nb == 0) && return 0.0
    return Float64(abs2(dot(ref, v)) / (na^2 * nb^2))
end

function relative_norm_error(ref::AbstractVector, v::AbstractVector)
    na = Float64(norm(ref))
    nb = Float64(norm(v))
    return na == 0.0 ? abs(nb - na) : abs(nb - na) / na
end

# ---------------------------------------------------------------------------
# ITensor MPS (engine=itensor)
# ---------------------------------------------------------------------------

function prepare_mps_ops(gates, sites)
    ops = ITensor[]
    for g in gates
        qs = Int.(g["qubits"])
        pr = Float64.(get(g, "params", Any[]))
        nm = lowercase(String(g["name"]))
        if nm == "ry"
            push!(ops, ITensor(op("Ry", sites[qs[1] + 1]; θ = pr[1])))
        elseif nm == "rzz"
            push!(ops, ITensor(op("Rzz", sites[qs[1] + 1], sites[qs[2] + 1]; ϕ = pr[1] / 2)))
        else
            error("unsupported ITensor MPS gate $(nm)")
        end
    end
    return ops
end

function mps_dense_little(psi::MPS, sites)
    n = length(sites)
    T = psi[1]
    for j in 2:n
        T = T * psi[j]
    end
    a = array(T)
    order = [findfirst(isequal(sites[i]), collect(inds(T))) for i in 1:n]
    return vec(permutedims(a, order))
end

function mps_expect_zz(psi::MPS, sites, n::Int, bond::Int)
    ph = ITensors.apply(op("Z", sites[1]), copy(psi); cutoff = 1e-14, maxdim = bond)
    ph = ITensors.apply(op("Z", sites[n]), ph; cutoff = 1e-14, maxdim = bond)
    val = inner(psi, ph)
    den = inner(psi, psi)
    return Float64(real(val / den))
end

function mps_expect_z0(psi::MPS, sites, bond::Int)
    ph = ITensors.apply(op("Z", sites[1]), copy(psi); cutoff = 1e-14, maxdim = bond)
    val = inner(psi, ph)
    den = inner(psi, psi)
    return Float64(real(val / den))
end

function build_mpo_from_terms(kind::String, n::Int, params, sites)
    os = OpSum()
    if kind == "heisenberg"
        c = Float64(get(params, "coupling", 0.25))
        for i in 1:(n - 1), p in ("X", "Y", "Z")
            add!(os, c, p, i, p, i + 1)
        end
    elseif kind == "tfim"
        zz = Float64(get(params, "zz", 1.0))
        x = Float64(get(params, "x", 0.5))
        for i in 1:n
            add!(os, x, "X", i)
        end
        for i in 1:(n - 1)
            add!(os, zz, "Z", i, "Z", i + 1)
        end
    else
        error("unknown terms_kind $(kind)")
    end
    return MPO(os, sites)
end

# ---------------------------------------------------------------------------
# ITensorNetworks TTN (engine=itensor_ttn)
# ---------------------------------------------------------------------------

function prepare_ttn_ops(gates, s, vs)
    ops = ITensor[]
    for g in gates
        qs = Int.(g["qubits"])
        pr = Float64.(get(g, "params", Any[]))
        nm = lowercase(String(g["name"]))
        if nm == "ry"
            push!(ops, ITensor(op("Ry", only(s[vs[qs[1] + 1]]); θ = pr[1])))
        elseif nm == "rzz"
            push!(ops, ITensor(op("Rzz", only(s[vs[qs[1] + 1]]), only(s[vs[qs[2] + 1]]); ϕ = pr[1] / 2)))
        else
            error("unsupported ITensor TTN gate $(nm)")
        end
    end
    return ops
end

function build_ttn_state(s, n::Int)
    return ITensorNetworks.ttn(v -> "Up", s)
end

function apply_ttn_ops(ttn, ops, bond::Int)
    for opi in ops
        ttn = ITensors.apply(opi, ttn; cutoff = 1e-14, maxdim = bond)
    end
    return ttn
end

function ttn_dense_little(ttn, vs, s)
    ct = contract(ttn)
    a = array(ct)
    order = [findfirst(isequal(only(s[v])), collect(inds(ct))) for v in vs]
    return vec(permutedims(a, order))
end

function ttn_expect_z0(ttn, vs)
    tt = deepcopy(ttn)
    ex = ITensorNetworks.expect("Z", tt; vertices = [vs[1]])
    return real_scalar(ex[vs[1]])
end

# ---------------------------------------------------------------------------
# Handler prepare / sample
# ---------------------------------------------------------------------------

function handler_prepare(engine::String, row, inputs::String)
    op = String(row["op"])
    params = get(row, "params", Dict{String, Any}())
    needed = needed_metrics(row)
    st = Dict{String, Any}("op" => op, "needed" => needed, "engine" => engine)

    if op in ("mps_circuit_expectation", "mps_bond_expectation", "mps_bond_tvd")
        n = Int(params["n"])
        gates_path = joinpath(inputs, "gates", String(params["gates_key"]) * ".json")
        gates = JSON.parsefile(gates_path)["gates"]
        sites = siteinds("Qubit", n)
        ops = prepare_mps_ops(gates, sites)
        st["n"] = n
        st["sites"] = sites
        st["ops"] = ops
        if op == "mps_bond_tvd"
            chi = Int(params["chi"])
            ref = load_ref(inputs, String(params["ref_file"]))
            st["chi"] = chi
            st["ref_probs"] = normalized_probs(ref)
        else
            st["bond"] = Int(params["bond"])
            st["need_zz"] = "zz" in needed
            st["need_z0"] = "z0" in needed
        end
    elseif op in ("mpo_build", "mpo_expect", "mpo_apply")
        if engine != "itensor"
            throw(NotOffered("ITensor MPO lane requires engine=itensor"))
        end
        n = Int(params["n"])
        sites = siteinds("Qubit", n)
        kind = String(get(params, "terms_kind", "heisenberg"))
        st["n"] = n
        st["sites"] = sites
        st["kind"] = kind
        st["params"] = params
        st["max_bond"] = Int(get(params, "max_bond", 32))
        st["cutoff"] = Float64(get(params, "cutoff", 1e-14))
        if op == "mpo_build"
            st["psi0"] = productMPS(sites, fill("0", n))
        else
            st["H"] = build_mpo_from_terms(kind, n, params, sites)
            st["psi0"] = productMPS(sites, fill("0", n))
        end
    elseif op in ("ttn_gate", "ttn_from_dense", "ttn_contract", "ttn_expect")
        if engine != "itensor_ttn"
            throw(NotOffered("ITensorNetworks TTN lane requires engine=itensor_ttn"))
        end
        if op == "ttn_from_dense"
            throw(NotOffered("ITensorNetworks 0.22.0 dense TTN constructor is broken upstream; not offered"))
        end
        n = Int(params["n"])
        bond = Int(get(params, "bond", 16))
        gates_path = joinpath(inputs, "gates", String(params["gates_key"]) * ".json")
        gates = JSON.parsefile(gates_path)["gates"]
        g = named_comb_tree((n, 1))
        vs = collect(NamedGraphs.vertices(g))
        s = ITensorNetworks.siteinds("Qubit", g)
        ops = prepare_ttn_ops(gates, s, vs)
        st["n"] = n
        st["bond"] = bond
        st["vs"] = vs
        st["s"] = s
        st["ops"] = ops
        if op == "ttn_contract"
            st["ref"] = load_ref(inputs, String(params["ref_file"]))
            st["ttn"] = apply_ttn_ops(build_ttn_state(s, n), ops, bond)
        elseif op == "ttn_expect"
            st["ttn"] = apply_ttn_ops(build_ttn_state(s, n), ops, bond)
        end
    else
        throw(NotOffered("Julia worker does not implement op $(op)"))
    end
    return st
end

function handler_sample(st::Dict{String, Any})
    op = String(st["op"])
    needed = st["needed"]
    metrics = Dict{String, Any}()

    if op == "mps_circuit_expectation" || op == "mps_bond_expectation"
        n = st["n"]
        bond = st["bond"]
        sites = st["sites"]
        ops = st["ops"]
        t0 = time_ns()
        psi = productMPS(sites, fill("0", n))
        psi = ITensors.apply(ops, psi; cutoff = 1e-14, maxdim = bond)
        if get(st, "need_zz", false)
            metrics["zz"] = mps_expect_zz(psi, sites, n, bond)
        end
        if get(st, "need_z0", false)
            metrics["z0"] = mps_expect_z0(psi, sites, bond)
        end
        dt = (time_ns() - t0) / 1e9
    elseif op == "mps_bond_tvd"
        n = st["n"]
        chi = st["chi"]
        sites = st["sites"]
        ops = st["ops"]
        ref_probs = st["ref_probs"]
        t0 = time_ns()
        psi = productMPS(sites, fill("0", n))
        psi = ITensors.apply(ops, psi; cutoff = 1e-14, maxdim = chi)
        v = mps_dense_little(psi, sites)
        ns = norm_sq(v)
        p = normalized_probs(v)
        tvd = 0.5 * sum(abs.(p .- ref_probs))
        dt = (time_ns() - t0) / 1e9
        if "norm_sq" in needed
            metrics["norm_sq"] = ns
        end
        if "tvd" in needed
            metrics["tvd"] = Float64(tvd)
        end
    elseif op == "mpo_build"
        sites = st["sites"]
        n = st["n"]
        kind = st["kind"]
        params = st["params"]
        psi0 = st["psi0"]
        t0 = time_ns()
        H = build_mpo_from_terms(kind, n, params, sites)
        dt = (time_ns() - t0) / 1e9
        val = inner(psi0', H, psi0)
        metrics["expectation"] = Float64(real(val))
    elseif op == "mpo_expect"
        psi0 = st["psi0"]
        H = st["H"]
        t0 = time_ns()
        val = inner(psi0', H, psi0)
        dt = (time_ns() - t0) / 1e9
        metrics["expectation"] = Float64(real(val))
    elseif op == "mpo_apply"
        sites = st["sites"]
        n = st["n"]
        psi0 = st["psi0"]
        H = st["H"]
        bond = st["max_bond"]
        cutoff = st["cutoff"]
        t0 = time_ns()
        psi = productMPS(sites, fill("0", n))
        psi2 = apply(H, copy(psi); cutoff = cutoff, maxdim = bond)
        dt = (time_ns() - t0) / 1e9
        metrics["overlap"] = Float64(real(inner(psi0, psi2)))
    elseif op == "ttn_gate"
        s = st["s"]
        n = st["n"]
        ops = st["ops"]
        bond = st["bond"]
        vs = st["vs"]
        t0 = time_ns()
        ttn = build_ttn_state(s, n)
        ttn = apply_ttn_ops(ttn, ops, bond)
        dt = (time_ns() - t0) / 1e9
        metrics["z0"] = ttn_expect_z0(ttn, vs)
    elseif op == "ttn_contract"
        vs = st["vs"]
        s = st["s"]
        ttn = st["ttn"]
        ref = st["ref"]
        t0 = time_ns()
        v = ttn_dense_little(ttn, vs, s)
        dt = (time_ns() - t0) / 1e9
        if "fidelity" in needed
            metrics["fidelity"] = normalized_fidelity(ref, v)
        end
        if "rel_norm_error" in needed
            metrics["rel_norm_error"] = relative_norm_error(ref, v)
        end
    elseif op == "ttn_expect"
        vs = st["vs"]
        ttn = st["ttn"]
        tt = deepcopy(ttn)  # copy outside timer: expect mutates
        t0 = time_ns()
        ex = ITensorNetworks.expect("Z", tt; vertices = [vs[1]])
        val = real_scalar(ex[vs[1]])
        dt = (time_ns() - t0) / 1e9
        metrics["z0"] = val
    else
        throw(NotOffered("unsupported op $(op)"))
    end
    return dt, metrics
end

# ---------------------------------------------------------------------------
# Protocol loop
# ---------------------------------------------------------------------------

function _metrics_ok(metrics)
    for (k, v) in metrics
        if v isa Number && !isfinite(v)
            return false, "non-finite metric $(k)"
        end
    end
    return true, ""
end

function main()
    engine = ""
    inputs = ""
    i = 1
    while i <= length(ARGS)
        a = ARGS[i]
        if startswith(a, "--engine=")
            engine = String(split(a, "=", limit = 2)[2])
        elseif a == "--engine" && i < length(ARGS)
            i += 1
            engine = String(ARGS[i])
        elseif startswith(a, "--inputs=")
            inputs = String(split(a, "=", limit = 2)[2])
        elseif a == "--inputs" && i < length(ARGS)
            i += 1
            inputs = String(ARGS[i])
        end
        i += 1
    end
    if isempty(engine) || isempty(inputs)
        println(stderr, "usage: worker_julia.jl --engine=<itensor|itensor_ttn> --inputs=<dir>")
        exit(2)
    end

    proto = stdout
    redirect_stdout(stderr)

    function emit(id, cmd::String, status::String, dt, metrics, error; extra = nothing)
        payload = Dict{String, Any}(
            "protocol_version" => PROTOCOL_VERSION,
            "id" => id,
            "cmd" => cmd,
            "engine" => engine,
            "ok" => status == "ok",
            "status" => status,
            "dt_s" => dt,
            "metrics" => metrics,
            "error" => error,
            "rss" => rss_info(),
        )
        if extra !== nothing
            for (k, v) in extra
                payload[k] = v
            end
        end
        line = JSON.json(payload)
        println(proto, PREFIX * line)
        flush(proto)
    end

    st = nothing
    println(stderr, "[worker_julia $(engine)] started inputs=$(inputs)")
    flush(stderr)

    for raw in eachline(stdin)
        line = strip(raw)
        isempty(line) && continue
        req = nothing
        try
            req = JSON.parse(line)
        catch e
            emit(nothing, "parse", "error", nothing, Dict{String, Any}(), "bad request json: " * string(e))
            continue
        end
        id = get(req, "id", nothing)
        cmd = String(get(req, "cmd", ""))
        try
            if cmd == "ping"
                emit(id, cmd, "ok", nothing, Dict{String, Any}(), nothing; extra = Dict{String, Any}("engine_info" => engine_info(engine)))
            elseif cmd == "validate"
                row = req["row"]
                st = handler_prepare(engine, row, inputs)
                t0 = time_ns()
                dt, metrics = handler_sample(st)
                dt = (time_ns() - t0) / 1e9
                okm, merr = _metrics_ok(metrics)
                if !okm
                    emit(id, cmd, "error", dt, Dict{String, Any}(), merr)
                else
                    emit(id, cmd, "ok", dt, metrics, nothing)
                end
            elseif cmd == "warmup" || cmd == "sample"
                if st === nothing
                    emit(id, cmd, "error", nothing, Dict{String, Any}(), "no validated handler")
                else
                    dt, metrics = handler_sample(st)
                    okm, merr = _metrics_ok(metrics)
                    if !okm
                        emit(id, cmd, "error", dt, Dict{String, Any}(), merr)
                    else
                        emit(id, cmd, "ok", dt, metrics, nothing)
                    end
                end
            elseif cmd == "shutdown"
                emit(id, cmd, "ok", nothing, Dict{String, Any}(), nothing)
                break
            else
                emit(id, cmd, "error", nothing, Dict{String, Any}(), "unknown command $(cmd)")
            end
        catch e
            status = e isa NotOffered ? "not_offered" : "error"
            msg = string(typeof(e), ": ", sprint(showerror, e))
            println(stderr, "[worker_julia $(engine)] command $(cmd) failed: ", msg)
            showerror(stderr, e, catch_backtrace())
            println(stderr)
            flush(stderr)
            emit(id, cmd, status, nothing, Dict{String, Any}(), msg)
        end
    end
    println(stderr, "[worker_julia $(engine)] exiting")
    flush(stderr)
end

main()
