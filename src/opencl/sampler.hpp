/**
 * @file
 *
 * @brief Definition of the @ref sampler_t wrapper class - used in OpenCL kernel
 * to access image objects - and related named constructor idios for it.
 */
#ifndef OPENCL_WRAPPERS_SAMPLER_HPP_
#define OPENCL_WRAPPERS_SAMPLER_HPP_

#include "types.hpp"

namespace opencl {
namespace image {
namespace sampler {

namespace detail {

handle_t create(
    context::handle_t context_handle,
    bool normalized_coordinates,
    addressing_mode_t addressing_mode,
    filtering_mode_t filtering_mode);

} // namespace detail

/**
 * Wrap the constituent fields of a @ref image::sampler_t object, with an actual such object.
 *
 * @ingroup nci_wrap
 *
 * @param[in] platform_handle  handle of the OpenCL platform on which the sampler and its context
 *                             exist.
 * @param[in] context_handle   handle of the context in which the sampler is defined, including
 *                             the devices on which it may be used.
 * @param[in] handle           of the sampler itself
 * @param[in] owning           if true, the created object will own @p handle, and will
 *                             have the OpenCL driver release the it on destruction;
 *                             if false, the created object will be a non-owning reference
 *                             for more convenient use than the raw handle, but which does
 *                             nothing on destruction; and it will assume the handle remains
 *                             valid throughout its lifetime.
 */
sampler_t wrap(
    platform::handle_t  platform_handle,
    context::handle_t   context_handle,
    sampler::handle_t   handle,
    bool                owning) noexcept;

/**
 * Obtain a fully-usable sampler object from its raw OpenCL handle and no other information.
 *
 * @ingroup nci_from_handle
 *
 * @param owning if true, the created object will own @p handle, and
 *               will have the OpenCL driver release the it on destruction;
 *               if false, the created object will only reference the program
 *               (via its handle), assume @p handle remains valid
 *               throughout its lifetime, and do nothing with it on destruction.
 *
 * @return a sampler object with its extra information fields resolved.
 */
sampler_t from_handle(handle_t handle, bool owning = false);

sampler_t create(
    context_t const&  context,
    bool              normalized_coordinates,
    addressing_mode_t addressing_mode,
    filtering_mode_t  filtering_mode);

} // namespace sampler

class sampler_t {
public:
    using handle_type = sampler::handle_t;

    friend sampler_t sampler::wrap(
        platform::handle_t  platform_handle,
        context::handle_t   context_handle,
        sampler::handle_t   handle,
        bool                owning) noexcept;

protected:
    platform::handle_t platform_handle_;
    context::handle_t context_handle_;
    handle_type handle_;
    detail::handle_ownership_token<sampler_t> ownership_token_;

    sampler_t(
        platform::handle_t  platform_handle,
        context::handle_t   context_handle,
        handle_type         handle,
        bool                owning) noexcept
    : platform_handle_(platform_handle), context_handle_(context_handle), handle_(handle), ownership_token_(owning, handle) { }

public:
    platform::handle_t platform_handle() const noexcept { return platform_handle_; }
    context::handle_t context_handle() const noexcept { return context_handle_; }
    handle_type handle() const noexcept { return handle_; }
    bool owning() const noexcept { return ownership_token_.has_token(); }

    platform_t platform() const noexcept;
    context_t context() const noexcept;

    // methods based on getinfo
    filtering_mode_t filtering_mode() const;
    addressing_mode_t addressing_mode() const;
    bool normalized_coordinates() const;

    // TODO: methods for the MIP filter mode and LOD_MIN, LOD_MAX
}; // class sampler_t

} // namespace image
} // namespace opencl

#endif // OPENCL_WRAPPERS_SAMPLER_HPP_
