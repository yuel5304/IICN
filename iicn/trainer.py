"""Shared IICN training and evaluation loop, independent of dataset/model selection."""
import copy
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F


def toggle(model, requires_grad):
    for param in model.parameters():
        param.requires_grad_(requires_grad)

def impute(generator, x, mask):
    z = torch.rand_like(x) * 2 - 1
    generated = generator(torch.cat([mask * x + (1 - mask) * z, mask], dim=1))
    return x * mask + generated * (1 - mask)


@torch.no_grad()
def evaluate_paired(generator, discriminator, loader, device, mean, std, multiple, num_classes):
    generator.eval(); discriminator.eval()
    totals = dict(full_correct=0, inc_correct=0, full_nll=0., inc_nll=0., count=0)
    with torch.no_grad():
        for x, m, y, full_x in loader:
            x, m, y, full_x = x.to(device), m.to(device), y.to(device), full_x.to(device)
            full_prob = F.softmax(discriminator(full_x)[:, :num_classes], dim=1).clamp_min(1e-10)
            full_prob = full_prob / full_prob.sum(dim=1, keepdim=True).clamp_min(1e-10)
            totals['full_correct'] += (full_prob.argmax(1) == y).sum().item()
            totals['full_nll'] += F.nll_loss(full_prob.log(), y, reduction='sum').item()
            probs = 0
            for _ in range(multiple):
                sampled = impute(generator, x, m, mean, std)
                probs = probs + F.softmax(discriminator(sampled)[:, :num_classes], dim=1)
            probs = (probs / multiple).clamp_min(1e-10)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-10)
            totals['inc_correct'] += (probs.argmax(1) == y).sum().item()
            totals['inc_nll'] += F.nll_loss(probs.log(), y, reduction='sum').item()
            totals['count'] += len(y)
    n = max(1, totals['count'])
    return {'acc_full': totals['full_correct']/n, 'nll_full': totals['full_nll']/n, 'acc_inc': totals['inc_correct']/n, 'nll_inc': totals['inc_nll']/n}

class IICNTrainer:
    def __init__(self, generator, discriminator, train_loader, val_loader, test_loader, spec, args, run_dir):
        self.g, self.d = generator.to(args.device), discriminator.to(args.device)
        self.train_loader, self.val_loader, self.test_loader = train_loader, val_loader, test_loader
        self.spec, self.args = spec, args
        self.device = args.device
        self.run_dir = Path(run_dir)
        self.opt_g = torch.optim.Adam(self.g.parameters(), lr=args.glr, betas=(args.b1,args.b2))
        self.opt_d = torch.optim.Adam(self.d.parameters(), lr=args.dlr, betas=(args.b1,args.b2))
        self.snapshots = []
        self.step = 0

    def batch(self, x, mask, y, full_x):
        args = self.args
        self.step += 1
        x, mask, y = x.to(self.device), mask.to(self.device), y.to(self.device)
        complete = mask.flatten(1).bool().all(1)
        missing = ~complete
        has_complete = bool(complete.any())
        has_missing = bool(missing.any())
        x_com, y_com = x[complete], y[complete]
        x_miss, m_miss, y_miss = x[missing], mask[missing], y[missing]
        toggle(self.d, True); toggle(self.g, False)
        self.d.train(); self.g.eval()
        semantic = self.step % args.period >= args.period - args.L1
        ds, ys = [], []
        if has_complete:
            ds.append(x_com); ys.append(y_com)
        if has_missing:
            if semantic:
                with torch.no_grad(): new_x = impute(self.g, x_miss, m_miss, self.mean, self.std)
                target = y_miss
            else:
                with torch.no_grad(): new_x = impute(self.g, x_miss, m_miss, self.mean, self.std)
                target = torch.full_like(y_miss, self.spec.num_classes)
            ds.append(new_x); ys.append(target)
        if not ds:
            return None
        d_loss = F.cross_entropy(self.d(torch.cat(ds)), torch.cat(ys))
        self.opt_d.zero_grad(set_to_none=True)
        d_loss.backward(); self.opt_d.step()

        toggle(self.d, False); toggle(self.g, True)
        self.d.eval(); self.g.train()
        g_loss = torch.zeros((), device=self.device)
        if has_missing:
            x_hat = impute(self.g, x_miss, m_miss, self.mean, self.std)
            logits = self.d(x_hat, return_feat=True)
            p_fake = F.softmax(logits, dim=1)[:, self.spec.num_classes]
            adv = -torch.log1p(-p_fake.clamp(max=1-1e-8)).mean()
            #cls = F.cross_entropy(logits, y_miss)
            g_loss = adv #+ args.beta * cls
            
            
        if has_complete and args.recon_weight:
            # Borrow masks from training (avoid leak of missing true values).
            pool = self.train_loader.dataset.masks
            selected = torch.randint(len(pool), (len(x_com),))
            borrowed = pool[selected].to(self.device)
            out = impute(self.g, x_com, borrowed, self.mean, self.std)
            miss = 1 - borrowed
            recon = ((out - x_com).square() * miss).sum() / miss.sum().clamp_min(1)
            g_loss = g_loss + args.recon_weight * recon.sqrt()
        if g_loss.requires_grad:
            self.opt_g.zero_grad(set_to_none=True)
            g_loss.backward(); self.opt_g.step()
        return {'d_loss': d_loss.item(), 'g_loss': g_loss.item()}

    def fit(self):
        args = self.args
        best = -1
        history = self.run_dir / 'metrics.jsonl'
        for epoch in range(args.epochs):
            if epoch % args.snapshot_interval == 0:
                snap = copy.deepcopy(self.g).to(self.device).eval()
                toggle(snap, False)
                self.snapshots.append(snap)
                self.snapshots = self.snapshots[-args.max_snapshots:]
            rows=[]
            for batch in self.train_loader:
                result = self.batch(*batch)
                if result: rows.append(result)
            metrics = evaluate_paired(self.g, self.d, self.val_loader, self.device, self.mean, self.std, args.multiple, self.spec.num_classes)
            report = {'epoch': epoch+1, 'train_d_loss': sum(r['d_loss'] for r in rows)/max(1,len(rows)), 'train_g_loss': sum(r['g_loss'] for r in rows)/max(1,len(rows)), **{'val_'+k: v for k,v in metrics.items()}}
            print(json.dumps(report), flush=True)
            with history.open('a') as f: f.write(json.dumps(report)+'\n')
            if metrics['acc_inc'] > best:
                best = metrics['acc_inc']
                torch.save({'generator': self.g.state_dict(), 'discriminator': self.d.state_dict(), 'epoch':epoch+1, 'val':metrics, 'args':vars(args)}, self.run_dir/'best.pt')
        checkpoint = torch.load(self.run_dir/'best.pt', map_location=self.device, weights_only=False)
        self.g.load_state_dict(checkpoint['generator']);self.d.load_state_dict(checkpoint['discriminator'])
        test = evaluate_paired(self.g, self.d, self.test_loader, self.device, self.mean, self.std, args.multiple, self.spec.num_classes)
        with (self.run_dir/'test_metrics.json').open('w') as f: json.dump(test, f, indent=2)
        print('TEST', json.dumps(test), flush=True)
        return test
