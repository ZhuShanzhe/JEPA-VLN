/* Habitat's default EGL device is the first enumerated device. Offer only the
 * Mesa software device inside the isolated offline renderer process. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <string.h>
typedef void *Device;
typedef void (*Proc)(void);
typedef Proc (*Lookup)(const char *);
typedef unsigned (*Query)(int, Device *, int *);
typedef const char *(*Description)(Device, int);

static unsigned software_devices(int cap, Device *out, int *count) {
    Lookup lookup=(Lookup)dlsym(RTLD_NEXT,"eglGetProcAddress");
    Query query=(Query)lookup("eglQueryDevicesEXT");
    Description describe=(Description)lookup("eglQueryDeviceStringEXT");
    Device all[32]; int n=0,available=0;
    if (!count || !query(32,all,&n)) return 0;
    for(int i=0;i<n;i++){
        const char *ext=describe(all[i],0x3055);
        if (ext && strstr(ext,"EGL_MESA_device_software")) {
            if (out && available<cap) out[available]=all[i];
            available++;
        }
    }
    *count=(out && available>cap)?cap:available;
    return available>0;
}

Proc eglGetProcAddress(const char *name) {
    Lookup lookup=(Lookup)dlsym(RTLD_NEXT,"eglGetProcAddress");
    if (!strcmp(name,"eglQueryDevicesEXT")) return (Proc)software_devices;
    return lookup(name);
}
