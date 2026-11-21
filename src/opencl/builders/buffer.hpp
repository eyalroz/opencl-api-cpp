/**
 * @file
 *
 * @brief Implementation of {@ref opencl::builders::buffer_t} a builder-pattern class
 * for eaier construction of {@ref opencl::buffer_t} instances.
 */
#ifndef OPENCL_WRAPPERS_BUILDERS_BUFFER_HPP_
#define OPENCL_WRAPPERS_BUILDERS_BUFFER_HPP_

#include "../buffer.hpp"
#include "memory_object.hpp"

namespace opencl {

namespace builders {

/**
 * @brief A builder-pattern class yielding @ref opencl::buffer_t objects.
 *
 * @ingroup builders
 *
 * @todo Add suport for the following:
 *
 *   1. properties and clCreateBufferWithProperties
 *   2. CL_MEM_IMMUTABLE_EXT               if cl_ext_immutable_memory_objects
 *   3. CL_MEM_DEVICE_HANDLE_LIST_KHR      if cl_khr_external_memory,
 *   4. CL_MEM_DEVICE_PRIVATE_ADDRESS_EXT  if cl_ext_buffer_device_address
 */
class buffer_t : public detail::memory_object_t<buffer_t> {
public:
    using parent_type = memory_object_t<buffer_t>;
    using parent_type::parent_type;
protected:
    using flags_type = memory::flags_t;

public:
    buffer_t& size(size_t size);
    template <typename ContiguousContainer>
    buffer_t& size_by(ContiguousContainer && container);

    opencl::buffer_t create();
    opencl::buffer_t build();

    // Add support for sub-buffers... maybe

    void validate(bool ensure_sufficiency) const override;
}; // buffer_t

/// A slightly shorter-named construction idiom for the @ref buffer_t builder
inline buffer_t buffer() { return {}; }

} // namespace builders

namespace detail {

template <typename T>
using is_buffer_builder = std::is_same<remove_cvref_t<T>, builders::buffer_t>;

} // namespace detail

} // namespace opencl

#endif // OPENCL_WRAPPERS_BUILDERS_BUFFER_HPP_
