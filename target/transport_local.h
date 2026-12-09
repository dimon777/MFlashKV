/* Same-host backend for the same NVMe owner: no NIC and no registered regions.
 * The initiator supplies queue and payload memory as DMA-BUFs and rings the
 * doorbells through an mmap()ed BAR page. Mappings stay pinned until the
 * controller has stopped. */
#include <linux/mm.h>
#include <linux/version.h>

struct kt_local_map {
    struct dma_buf *buffer;
    struct kt_hbm_map ssd;
    u64 offset;
    u32 pages;
};
static struct kt_local_map local_maps[MFLASHKV_MAX_TARGETS][MFLASHKV_LOCAL_MAPS];
static struct file *local_owner[MFLASHKV_MAX_TARGETS];
/* Every open of the misc device shares one address space; STOP zaps through it. */
static struct address_space *local_mapping;

static u32 target_state(struct kt_target *t)
{
    return t->state;
}
static bool transport_prepared(const struct kt_target *t)
{
    return t->state!=MFLASHKV_NVME_READY;
}
static int transport_prepare(struct kt_target *t,const char *target_hca)
{
    return -EOPNOTSUPP;
}
static int transport_connect(struct kt_target *t,const struct mflashkv_endpoint *peer)
{
    return -EOPNOTSUPP;
}
static int transport_stop(struct kt_target *t)
{
    t->state=MFLASHKV_FAULTED;
    return 0;
}
static loff_t local_mmap_offset(unsigned int index,unsigned int qid)
{
    return (loff_t)((index<<8)|qid)<<PAGE_SHIFT;
}
/* Before the controller is disabled: no user mapping may outlive our claim on
 * the BAR. Later faults on a zapped PFN mapping raise SIGBUS. */
static void local_revoke_doorbells(unsigned int index)
{
    if(local_mapping)
        unmap_mapping_range(local_mapping,local_mmap_offset(index,0),(loff_t)256<<PAGE_SHIFT,1);
}
/* After the controller is disabled and its DMA has drained. */
static void local_release_maps(unsigned int index)
{
    unsigned int i;
    for(i=0;i<MFLASHKV_LOCAL_MAPS;i++) {
        struct kt_local_map *m=&local_maps[index][i];
        if(!m->buffer)continue;
        hbm_unmap(m->buffer,&m->ssd);
        dma_buf_put(m->buffer);
        memset(m,0,sizeof(*m));
    }
    local_owner[index]=NULL;
}
/* Walk the SSD's DMA view of [offset, offset + pages * 4096) inside a mapped
 * buffer. Fills one address per page when `out` is set. */
static int local_pages(struct kt_local_map *m,u64 offset,u32 pages,u64 *out)
{
    struct scatterlist *sg;
    u64 skip=m->offset+offset,remaining=(u64)pages*PAGE_SIZE;
    unsigned int i,count=0;
    int ret;
    for_each_sg(m->ssd.sgt->sgl,sg,m->ssd.sgt->nents,i) {
        struct mflashkv_dma_slice part;
        ret=mflashkv_slice_dma_segment(sg_dma_address(sg),sg_dma_len(sg),skip,remaining,&part);
        if(ret)return ret;
        skip=part.skip;remaining=part.remaining;
        if(!part.bytes)continue;
        ret=mflashkv_append_dma_slots(out,&count,pages,part.address,part.bytes);
        if(ret)return ret;
        if(!remaining)break;
    }
    return remaining || count!=pages?-EINVAL:0;
}
static int local_owned(struct file *owner,unsigned int index)
{
    struct kt_target *t;
    if(lifecycle!=READY)return -ENODEV;
    if(index>=nbdfs)return -EINVAL;
    t=&targets[index][0];
    if(!t->ssd || created[index]!=queue_count)return -ENODEV;
    if(local_owner[index] && local_owner[index]!=owner)return -EBUSY;
    return 0;
}
static long local_map_ioctl(struct file *owner,unsigned long arg)
{
    struct mflashkv_local_map r;
    struct kt_local_map *m=NULL;
    u64 *dma;
    unsigned int i;
    int ret;
    if(copy_from_user(&r,(void __user*)arg,sizeof(r)))return -EFAULT;
    if(r.dma_buf_fd<0 || !r.pages || r.pages>MFLASHKV_LOCAL_MAX_PAGES ||
       (r.offset&(PAGE_SIZE-1)))return -EINVAL;
    dma=kvmalloc_array(r.pages,sizeof(*dma),GFP_KERNEL);
    if(!dma)return -ENOMEM;
    mutex_lock(&target_lock);
    ret=local_owned(owner,r.index);
    if(ret)goto out;
    for(i=0;i<MFLASHKV_LOCAL_MAPS && !m;i++)
        if(!local_maps[r.index][i].buffer){m=&local_maps[r.index][i];r.handle=i;}
    if(!m){ret=-ENOSPC;goto out;}
    m->buffer=dma_buf_get(r.dma_buf_fd);
    if(IS_ERR(m->buffer)){ret=PTR_ERR(m->buffer);m->buffer=NULL;goto out;}
    if(r.offset>m->buffer->size || (u64)r.pages*PAGE_SIZE>m->buffer->size-r.offset){ret=-EINVAL;goto put;}
    ret=hbm_map(m->buffer,&targets[r.index][0].ssd->dev,&m->ssd);
    if(ret)goto put;
    m->offset=r.offset;m->pages=r.pages;
    ret=local_pages(m,0,r.pages,dma);
    if(!ret && copy_to_user(u64_to_user_ptr(r.dma_addresses),dma,(size_t)r.pages*sizeof(*dma)))ret=-EFAULT;
    if(!ret && copy_to_user((void __user*)arg,&r,sizeof(r)))ret=-EFAULT;
    /* No SSD command can name these pages yet: release on any failure. */
    if(ret){hbm_unmap(m->buffer,&m->ssd);goto put;}
    local_owner[r.index]=owner;
    goto out;
put:
    dma_buf_put(m->buffer);memset(m,0,sizeof(*m));
out:
    mutex_unlock(&target_lock);
    kvfree(dma);return ret;
}
static int local_queue_range(struct kt_local_map *m,u64 offset,size_t bytes,dma_addr_t *first)
{
    const u32 pages=DIV_ROUND_UP(bytes,PAGE_SIZE);
    u64 *dma;
    int ret;
    if((offset&(PAGE_SIZE-1)) || offset/PAGE_SIZE>=m->pages || pages>m->pages-offset/PAGE_SIZE)return -EINVAL;
    dma=kmalloc_array(pages,sizeof(*dma),GFP_KERNEL);
    if(!dma)return -ENOMEM;
    ret=local_pages(m,offset,pages,dma);
    /* NVMe queues use PC=1: -EXDEV names a range the SSD sees as fragmented. */
    if(!ret)ret=mflashkv_contiguous_dma_slots(dma,pages,0,pages);
    if(!ret)*first=dma[0];
    kfree(dma);return ret;
}
static long local_queue_ioctl(struct file *owner,unsigned long arg)
{
    struct mflashkv_local_queue r;
    struct kt_local_map *m;
    struct kt_target *t;
    resource_size_t sqdb;
    int ret;
    if(copy_from_user(&r,(void __user*)arg,sizeof(r)))return -EFAULT;
    if((r.max_depth && (r.max_depth<2 || !is_power_of_2(r.max_depth))) || r.handle>=MFLASHKV_LOCAL_MAPS)return -EINVAL;
    mutex_lock(&target_lock);
    ret=local_owned(owner,r.index);
    if(ret)goto out;
    if(local_owner[r.index]!=owner || !r.qid || r.qid>queue_count || r.qid>255){ret=-EINVAL;goto out;}
    t=&targets[r.index][r.qid-1];
    m=&local_maps[r.index][r.handle];
    if(!m->buffer){ret=-ENOENT;goto out;}
    if(t->state){ret=-EBUSY;goto out;}
    if(r.max_depth && r.max_depth<t->ep.depth)t->ep.depth=r.max_depth;
    ret=local_queue_range(m,r.sq_offset,(size_t)t->ep.depth*64,&t->sq_dma);
    if(!ret)ret=local_queue_range(m,r.cq_offset,(size_t)t->ep.depth*16,&t->cq_dma);
    if(ret)goto out;
    sqdb=NVME_REG_DBS+(2*r.qid)*t->ep.db_stride;
    if(offset_in_page(sqdb)+t->ep.db_stride+4>PAGE_SIZE){ret=-EOPNOTSUPP;goto out;}
    ret=create_io_queues(&targets[r.index][0],t);
    /* On failure the controller may own the CQ: only STOP recovers this QID. */
    if(ret){t->state=MFLASHKV_FAULTED;goto out;}
    live_qps[r.index]++;
    t->state=MFLASHKV_PREPARED;
    r.abi=MFLASHKV_LOCAL_ABI;r.depth=t->ep.depth;r.nsid=t->ep.nsid;
    r.lba_bytes=t->ep.lba_bytes;r.db_stride=t->ep.db_stride;r.ns_blocks=t->ep.ns_blocks;
    r.sq_doorbell=offset_in_page(sqdb);r.cq_doorbell=r.sq_doorbell+t->ep.db_stride;r.max_pages=max_transfer_pages[r.index];
    r.doorbell_mmap=local_mmap_offset(r.index,r.qid);
    if(copy_to_user((void __user*)arg,&r,sizeof(r)))ret=-EFAULT;
out:
    mutex_unlock(&target_lock);return ret;
}
/* One uncached page holding this queue's SQ tail and CQ head doorbells. */
static int target_mmap(struct file *file,struct vm_area_struct *vma)
{
    const unsigned int index=vma->vm_pgoff>>8,qid=vma->vm_pgoff&255;
    struct kt_target *t;
    resource_size_t sqdb;
    int ret;
    if(!capable(CAP_SYS_RAWIO))return -EPERM;
    if(vma->vm_end-vma->vm_start!=PAGE_SIZE || !(vma->vm_flags&VM_SHARED))return -EINVAL;
    mutex_lock(&target_lock);
    ret=local_owned(file,index);
    if(ret)goto out;
    if(local_owner[index]!=file || !qid || qid>queue_count){ret=-EINVAL;goto out;}
    t=&targets[index][qid-1];
    if(t->state!=MFLASHKV_PREPARED){ret=-ENODEV;goto out;}
    sqdb=pci_resource_start(t->ssd,0)+NVME_REG_DBS+(2*qid)*t->ep.db_stride;
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6,3,0)
    vm_flags_set(vma,VM_IO|VM_PFNMAP|VM_DONTEXPAND|VM_DONTDUMP|VM_DONTCOPY);
#else
    vma->vm_flags|=VM_IO|VM_PFNMAP|VM_DONTEXPAND|VM_DONTDUMP|VM_DONTCOPY;
#endif
    vma->vm_page_prot=pgprot_noncached(vma->vm_page_prot);
    ret=io_remap_pfn_range(vma,vma->vm_start,sqdb>>PAGE_SHIFT,PAGE_SIZE,vma->vm_page_prot);
out:
    mutex_unlock(&target_lock);return ret;
}
