#pragma once

#include <memory>
#include <utility>
#include <vector>

namespace pocketregister_native {

template <typename T>
struct OverwriteAllocator : std::allocator<T> {
    using value_type = T;

    template <typename U>
    struct rebind {
        using other = OverwriteAllocator<U>;
    };

    OverwriteAllocator() noexcept = default;

    template <typename U>
    OverwriteAllocator(const OverwriteAllocator<U>&) noexcept {}

    template <typename U>
    void construct(U* pointer) {
        ::new (static_cast<void*>(pointer)) U;
    }

    template <typename U, typename... Args>
    void construct(U* pointer, Args&&... args) {
        ::new (static_cast<void*>(pointer)) U(std::forward<Args>(args)...);
    }
};

using CostBuffer = std::vector<double, OverwriteAllocator<double>>;

}  // namespace pocketregister_native
